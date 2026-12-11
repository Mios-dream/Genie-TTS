"""管理角色模型文件、ONNX Runtime 会话及其缓存。"""

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import onnx
import onnxruntime
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

from .Core.Config import get_config
from .Core.Resources import ensure_exists
from .Core.SplitRoberta import SplitRoberta
from .Utils.Utils import LRUCacheDict

onnxruntime.set_default_logger_severity(3)
logger = logging.getLogger(__name__)


class GSVModelFile:
    """角色目录中模型文件和运行时优化文件的统一命名。"""
    T2S_ENCODER_WEIGHT_FP32 = "t2s_encoder_fp32.bin"
    T2S_ENCODER_FP32: str = 't2s_encoder_fp32.onnx'

    T2S_FIRST_STAGE_DECODER_FP32: str = 't2s_first_stage_decoder_fp32.onnx'
    T2S_FIRST_STAGE_DECODER_INT8: str = 't2s_first_stage_decoder_int8.onnx'
    T2S_STAGE_DECODER_FP32: str = 't2s_stage_decoder_fp32.onnx'
    T2S_STAGE_DECODER_INT8: str = 't2s_stage_decoder_int8.onnx'
    T2S_DECODER_WEIGHT_FP16: str = 't2s_shared_fp16.bin'

    VITS_FP32: str = 'vits_fp32.onnx'
    VITS_WEIGHT_FP16: str = 'vits_fp16.bin'

    PROMPT_ENCODER: str = 'prompt_encoder_fp32.onnx'
    PROMPT_ENCODER_WEIGHT_FP16: str = 'prompt_encoder_fp16.bin'

    T2S_DECODER_WEIGHT_FP32: str = 't2s_shared_fp32.bin'
    VITS_WEIGHT_FP32: str = 'vits_fp32.bin'
    PROMPT_ENCODER_WEIGHT_FP32: str = 'prompt_encoder_fp32.bin'

    @staticmethod
    def preoptimized_vits_name() -> str:
        """返回当前 ONNX Runtime 版本对应的声码器优化图名称。"""
        return f"vits_fp32_cpu_ort_{onnxruntime.__version__}.onnx"

    @staticmethod
    def preoptimized_decoder_name(int8_name: str) -> str:
        """返回当前 ONNX Runtime 版本对应的 INT8 解码图名称。"""
        return f"{os.path.splitext(int8_name)[0]}_cpu_ort_{onnxruntime.__version__}.onnx"

    @staticmethod
    def preoptimized_decoder_weights() -> str:
        """返回优化解码图共享权重的文件名称。"""
        return f"t2s_int8_shared_cpu_ort_{onnxruntime.__version__}.bin"

    @staticmethod
    def append_kv_decoder_name() -> str:
        """返回原地 KV 解码图名称。"""
        return f"t2s_stage_decoder_int8_append_kv_cpu_ort_{onnxruntime.__version__}.onnx"


@dataclass(frozen=True, slots=True)
class GSVModel:
    """已经打开的角色推理会话集合。"""
    T2S_ENCODER: InferenceSession
    T2S_FIRST_STAGE_DECODER: InferenceSession
    T2S_STAGE_DECODER: InferenceSession
    VITS: InferenceSession
    PROMPT_ENCODER: Optional[InferenceSession] = None
    PROMPT_ENCODER_PATH: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Character:
    """角色的轻量注册信息，不持有 ONNX Runtime 会话。"""
    directory: Path
    language: str
    prompt_encoder_path: Path | None

    @classmethod
    def from_directory(cls, directory: str, language: str) -> "Character":
        """校验角色目录并创建注册信息。"""
        path = Path(directory).resolve()
        files = GSVModelFile
        required = (
            files.T2S_ENCODER_FP32,
            files.T2S_ENCODER_WEIGHT_FP32,
            files.T2S_FIRST_STAGE_DECODER_FP32,
            files.T2S_STAGE_DECODER_FP32,
            files.VITS_FP32,
        )
        missing = [name for name in required if not (path / name).is_file()]
        alternatives = (
            (files.T2S_DECODER_WEIGHT_FP32, files.T2S_DECODER_WEIGHT_FP16),
            (files.VITS_WEIGHT_FP32, files.VITS_WEIGHT_FP16),
        )
        for names in alternatives:
            if not any((path / name).is_file() for name in names):
                missing.append(" or ".join(names))
        if missing:
            raise FileNotFoundError(f"Invalid voice model directory {path}: missing {', '.join(missing)}")
        prompt_encoder = path / GSVModelFile.PROMPT_ENCODER
        return cls(path, language, prompt_encoder if prompt_encoder.is_file() else None)


def candidate_roberta_dirs(base_dir: str) -> List[str]:
    """按配置目录、同级 RoBERTa 目录的顺序返回去重后的候选路径。"""
    dirs = [base_dir]
    genie_data_dir = os.path.dirname(os.path.normpath(base_dir))
    if os.path.isdir(genie_data_dir):
        for entry in os.scandir(genie_data_dir):
            if entry.is_dir() and "roberta" in entry.name.lower():
                dirs.append(entry.path)
    return list(dict.fromkeys(map(os.path.normpath, dirs)))


def resolve_roberta_assets(base_dir: str, variant: str) -> Tuple[Optional[str], Optional[str]]:
    """在同一候选目录中配对模型图和 tokenizer，兼容 Genie 与 Hugging Face 布局。

    分段变体返回 JSON 清单路径。找不到配对文件时返回两个 None。
    """
    model_names_by_variant = {
        "fp32": ("RoBERTa.onnx", "model.onnx", "model_fp16.onnx"),
        "fp32-external": ("model_fp32_external.onnx",),
        "fp32-split": ("model_fp32_split.json",),
        "fp16": ("model_fp16.onnx", "RoBERTa.onnx", "model.onnx"),
        "int8": ("model_int8.onnx",),
    }
    if variant.startswith("int8-layers-"):
        layer_suffix = variant.removeprefix("int8-layers-").replace("-", "_")
        model_names = (f"model_int8_layers_{layer_suffix}.onnx",)
    else:
        model_names = model_names_by_variant[variant]
    tokenizer_rel_paths = (
        os.path.join("roberta_tokenizer", "tokenizer.json"),
        "tokenizer.json",
    )

    for directory in candidate_roberta_dirs(base_dir):
        model_path = next(
            (os.path.join(directory, name) for name in model_names if os.path.isfile(os.path.join(directory, name))),
            None,
        )
        if model_path is None and variant in {"fp32", "fp16"} and os.path.isdir(directory):
            fallback_onnx = sorted(
                entry.path
                for entry in os.scandir(directory)
                if entry.is_file() and entry.name.lower().endswith(".onnx")
            )
            if fallback_onnx:
                model_path = fallback_onnx[0]
        tokenizer_path = next(
            (
                os.path.join(directory, rel_path)
                for rel_path in tokenizer_rel_paths
                if os.path.isfile(os.path.join(directory, rel_path))
            ),
            None,
        )
        if model_path and tokenizer_path:
            return model_path, tokenizer_path

    return None, None


def load_session_with_fp16_conversion(
        onnx_path: str,
        fp16_bin_path: str,
        providers: List[str],
        sess_options: Optional[onnxruntime.SessionOptions] = None
) -> InferenceSession:
    """把 FP16 外置权重转换为内存中的 FP32 ONNX 会话。"""
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX Model not found: {onnx_path}")
    if not os.path.exists(fp16_bin_path):
        raise FileNotFoundError(f"FP16 Weight file not found: {fp16_bin_path}")

    model_proto = onnx.load(onnx_path, load_external_data=False)
    fp16_data = np.fromfile(fp16_bin_path, dtype=np.float16)
    fp32_data = fp16_data.astype(np.float32)
    fp32_bytes = fp32_data.tobytes()

    # 遍历并修补模型中的 External Data Initializers
    for tensor in model_proto.graph.initializer:
        # 检查该 Tensor 是否使用外部数据
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            offset = 0
            length = 0
            # 解析外部数据信息
            for entry in tensor.external_data:
                if entry.key == 'offset':
                    offset = int(entry.value)
                elif entry.key == 'length':
                    length = int(entry.value)

            if offset + length > len(fp32_bytes):
                logger.warning(
                    f"Tensor {tensor.name} requested a data range that exceeds the size of the provided bin file. "
                    f"Offset: {offset}, Length: {length}, Buffer: {len(fp32_bytes)}"
                )
                continue

            tensor_data = fp32_bytes[offset: offset + length]
            tensor.raw_data = tensor_data

            del tensor.external_data[:]
            tensor.data_location = onnx.TensorProto.DEFAULT

    return InferenceSession(
        model_proto.SerializeToString(),
        providers=providers,
        sess_options=sess_options,
    )


def create_session_options() -> onnxruntime.SessionOptions:
    """按固定配置创建所有 ONNX Runtime 会话共用的选项。"""
    config = get_config()
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = config.ort_intra_op_threads
    options.inter_op_num_threads = 1
    if config.low_memory_mode:
        options.add_session_config_entry("session.disable_prepacking", "1")
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    return options


class ModelManager:
    """管理角色注册、按需加载和有界的角色会话缓存。"""

    def __init__(self) -> None:
        """初始化轻量注册表和资源锁。"""
        self._characters: dict[str, Character] = {}
        self._models: LRUCacheDict | None = None
        self._character_lock = threading.Lock()
        self.providers = ["CPUExecutionProvider"]

        self.roberta_model: Optional[InferenceSession | SplitRoberta] = None
        self.roberta_tokenizer: Optional[Tokenizer] = None
        self.roberta_lock = threading.RLock()

    def load_roberta_model(self) -> bool:
        """按配置加载 RoBERTa，已加载的会话直接复用。

        调用方须持有 roberta_lock。指定的分段或 INT8 等专用变体缺少资源时
        抛出 FileNotFoundError，会话创建失败时记录日志并返回 False。
        """
        if self.roberta_model is not None and self.roberta_tokenizer is not None:
            return True

        config = get_config()
        directory = str(config.roberta_model_dir)
        variant = config.roberta_variant
        model_path, tokenizer_path = resolve_roberta_assets(directory, variant)
        if not model_path or not tokenizer_path:
            if variant in {"fp32-external", "fp32-split", "int8"} or variant.startswith("int8-layers-"):
                raise FileNotFoundError(
                    f"roberta_variant={variant} requires its matching ONNX file. "
                    "Prepare it with genie_tts.Converter.quantize_t2s."
                )
            logger.warning(
                "RoBERTa assets not found. Looked under: %s",
                ", ".join(candidate_roberta_dirs(directory)),
            )
            return False

        try:
            tokenizer = Tokenizer.from_file(tokenizer_path)
            if model_path.endswith("model_fp32_split.json"):
                self.roberta_model = SplitRoberta(model_path, create_session_options())
            else:
                self.roberta_model = self._open_session(Path(model_path))
            self.roberta_tokenizer = tokenizer
            logger.info("Successfully loaded RoBERTa model from %s", model_path)
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{model_path}'.\n"
                f"Details: {e}"
            )
        return False

    def unload_roberta_model(self) -> None:
        """释放 RoBERTa 会话和 tokenizer。"""
        with self.roberta_lock:
            self.roberta_model = None
            self.roberta_tokenizer = None

    def load_sv_model(self) -> InferenceSession:
        """打开一次性使用的说话人编码器会话。"""
        path = get_config().sv_model
        ensure_exists(path, "speaker encoder")
        return self._open_session(path)

    def load_cn_hubert(self) -> InferenceSession:
        """按配置打开一次性使用的中文 HuBERT 会话。"""
        config = get_config()
        directory = config.hubert_model_dir
        int8_model = directory / "chinese-hubert-base_int8.onnx"
        if config.use_int8_hubert and int8_model.is_file():
            return self._open_session(int8_model)
        path = directory / "chinese-hubert-base.onnx"
        ensure_exists(path, "HuBERT")
        return self._open_session(
            path,
            fp32_weights=directory / "chinese-hubert-base_weights.bin",
            fp16_weights=directory / "chinese-hubert-base_weights_fp16.bin",
        )

    @staticmethod
    def _prompt_encoder_weights(model_path: str | Path) -> tuple[Path, Path]:
        """返回参考编码图对应的 FP32 与 FP16 权重候选路径。"""
        directory = Path(model_path).parent
        return (
            directory / GSVModelFile.PROMPT_ENCODER_WEIGHT_FP32,
            directory / GSVModelFile.PROMPT_ENCODER_WEIGHT_FP16,
        )

    def prompt_encoder_key(self, model_path: str | Path) -> tuple:
        """返回 prompt encoder 及说话人模型的文件指纹。"""
        paths = (Path(model_path), *self._prompt_encoder_weights(model_path), get_config().sv_model)
        fingerprints = []
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            fingerprints.append((path, stat.st_mtime_ns, stat.st_size))
        return tuple(fingerprints)

    def load_prompt_encoder(self, model_path: str | Path) -> InferenceSession:
        """打开角色的 prompt encoder，会话由调用方决定其生命周期。"""
        fp32_path, fp16_path = self._prompt_encoder_weights(model_path)
        return self._open_session(Path(model_path), fp32_weights=fp32_path, fp16_weights=fp16_path)

    def get_character(self, name: str) -> Character | None:
        """返回角色注册信息。"""
        with self._character_lock:
            return self._characters.get(name.lower())

    def is_loaded(self, name: str) -> bool:
        """判断角色模型会话是否已在缓存中。"""
        with self._character_lock:
            return self._models is not None and name.lower() in self._models

    def get(self, name: str, *, expected: Character | None = None) -> GSVModel | None:
        """获取角色会话，必要时按需加载。

        未注册时返回 None。若传入 expected，角色在准备期间被更换时抛出 RuntimeError。
        """
        name = name.lower()
        with self._character_lock:
            character = self._characters.get(name)
            if character is None:
                return None
            if expected is not None and character != expected:
                raise RuntimeError(f"Character {name!r} changed while its input was being prepared.")
            return self._get_or_load(name, character)

    def load_character(self, character_name: str, model_dir: str, language: str) -> None:
        """校验并注册角色，非低内存模式下立即加载会话。"""
        name = character_name.lower()
        character = Character.from_directory(model_dir, language)
        with self._character_lock:
            if get_config().low_memory_mode:
                if self._characters.get(name) != character and self._models is not None:
                    self._models.pop(name, None)
                logger.info("Character %s registered for on-demand loading.", name)
            else:
                self._get_or_load(name, character)
            self._characters[name] = character

    def _get_or_load(self, name: str, character: Character) -> GSVModel:
        """在持有角色锁时获取会话，整组加载成功后才写入缓存。"""
        if self._models is None:
            self._models = LRUCacheDict(capacity=get_config().character_cache_size)
        if self._characters.get(name) == character and name in self._models:
            return self._models[name]

        model = self._load_voice(character)
        self._models[name] = model
        logger.info("Character %s loaded from %s.", name, character.directory)
        return model

    def _load_voice(self, character: Character) -> GSVModel:
        """按照优化图优先级打开角色的全部推理会话。"""
        files = GSVModelFile
        directory = character.directory
        config = get_config()
        use_preoptimized = config.low_memory_mode and self.providers == ["CPUExecutionProvider"]

        decoder_names = (files.T2S_FIRST_STAGE_DECODER_INT8, files.T2S_STAGE_DECODER_INT8)
        optimized = self._optimized_decoders(directory, decoder_names) if use_preoptimized else {}

        def load_decoder(fp32_name: str, int8_name: str) -> InferenceSession:
            """按 CPU 优化 INT8 图、普通 INT8 图、原始 FP32 图的顺序选择会话。"""
            path = directory / int8_name
            if int8_name in optimized:
                return self._open_session(optimized[int8_name], optimized=True)
            if path.is_file():
                return self._open_session(path)
            return self._open_session(
                directory / fp32_name,
                fp32_weights=directory / files.T2S_DECODER_WEIGHT_FP32,
                fp16_weights=directory / files.T2S_DECODER_WEIGHT_FP16,
            )

        prompt_path = character.prompt_encoder_path
        return GSVModel(
            T2S_ENCODER=self._open_session(directory / files.T2S_ENCODER_FP32),
            VITS=self._load_vits(directory, use_preoptimized),
            T2S_FIRST_STAGE_DECODER=load_decoder(files.T2S_FIRST_STAGE_DECODER_FP32, decoder_names[0]),
            T2S_STAGE_DECODER=load_decoder(files.T2S_STAGE_DECODER_FP32, decoder_names[1]),
            PROMPT_ENCODER=self.load_prompt_encoder(prompt_path) if prompt_path and not config.low_memory_mode else None,
            PROMPT_ENCODER_PATH=str(prompt_path) if prompt_path else None,
        )

    def _load_vits(self, directory: Path, use_preoptimized: bool) -> InferenceSession:
        """加载声码器，优先使用当前运行时的预优化图。"""
        files = GSVModelFile
        source = directory / files.VITS_FP32
        fp32_weights = directory / files.VITS_WEIGHT_FP32
        fp16_weights = directory / files.VITS_WEIGHT_FP16
        if use_preoptimized:
            optimized = directory / files.preoptimized_vits_name()
            sources = [path for path in (source, fp32_weights, fp16_weights) if path.is_file()]
            if optimized.with_suffix(".bin").is_file() and self._is_current(optimized, sources):
                return self._open_session(optimized, optimized=True)
        return self._open_session(source, fp32_weights=fp32_weights, fp16_weights=fp16_weights)

    def _optimized_decoders(self, directory: Path, decoder_names: tuple[str, str]) -> dict[str, Path]:
        """查找时间戳有效的 INT8 解码图和原地 KV 图。"""
        files = GSVModelFile
        shared_weights = directory / files.preoptimized_decoder_weights()
        graphs = {name: directory / files.preoptimized_decoder_name(name) for name in decoder_names}
        if not shared_weights.is_file() or not all(
            self._is_current(graph, [directory / name]) for name, graph in graphs.items()
        ):
            return {}

        if get_config().gpt_append_kv:
            append_graph = directory / files.append_kv_decoder_name()
            if self._is_current(append_graph, [shared_weights, *graphs.values()]):
                graphs[files.T2S_STAGE_DECODER_INT8] = append_graph
            else:
                logger.warning("Append-KV graph missing or stale. Run --append-kv-cache to regenerate it.")
        return graphs

    @staticmethod
    def _is_current(graph: Path, sources: list[Path]) -> bool:
        """判断优化图是否不早于所有源文件。"""
        try:
            timestamp = graph.stat().st_mtime_ns
            return all(path.stat().st_mtime_ns <= timestamp for path in sources)
        except FileNotFoundError:
            return False

    def _open_session(
        self,
        path: Path,
        *,
        optimized: bool = False,
        fp32_weights: Path | None = None,
        fp16_weights: Path | None = None,
    ) -> InferenceSession:
        """按优化图或外置权重方式打开 ONNX Runtime 会话。"""
        options = create_session_options()
        if optimized:
            options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        if fp16_weights and fp16_weights.is_file() and not (fp32_weights and fp32_weights.is_file()):
            return load_session_with_fp16_conversion(str(path), str(fp16_weights), self.providers, options)
        return InferenceSession(str(path), providers=self.providers, sess_options=options)

    def remove_character(self, character_name: str, *, expected: Character | None = None) -> None:
        """释放角色会话，同时保留注册信息以便下一次按需加载。"""
        name = character_name.lower()
        with self._character_lock:
            if self._models is not None and (expected is None or self._characters.get(name) == expected):
                self._models.pop(name, None)


model_manager: ModelManager = ModelManager()
