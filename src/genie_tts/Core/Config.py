"""进程级推理配置。

配置在第一次调用 initialize 或 get_config 时解析，并在当前进程中保持不变。
这样模型会话、缓存和推理线程不会因环境变量被中途修改而出现不一致。
"""

import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


_RESOURCE_PATHS = {
    "chinese_g2p_dir": ("Chinese_G2P_DIR", "G2P/ChineseG2P"),
    "english_g2p_dir": ("English_G2P_DIR", "G2P/EnglishG2P"),
    "hubert_model_dir": ("HUBERT_MODEL_DIR", "chinese-hubert-base"),
    "sv_model": ("SV_MODEL", "speaker_encoder.onnx"),
    "roberta_model_dir": ("ROBERTA_MODEL_DIR", "RoBERTa"),
}


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """保存已解析的绝对资源路径、推理选项和缓存容量。"""
    data_dir: Path
    chinese_g2p_dir: Path
    english_g2p_dir: Path
    hubert_model_dir: Path
    sv_model: Path
    roberta_model_dir: Path
    low_memory_mode: bool
    roberta_variant: str
    require_bert: bool
    ort_intra_op_threads: int
    gpt_append_kv: bool
    unload_after_inference: bool
    use_int8_hubert: bool
    character_cache_size: int
    reference_audio_cache_size: int

    def __post_init__(self) -> None:
        """规范化路径和模型变体，并检查参数的类型和取值范围。"""
        for name in ("data_dir", *_RESOURCE_PATHS):
            object.__setattr__(self, name, Path(getattr(self, name)).resolve())

        for name in (
            "low_memory_mode", "require_bert", "gpt_append_kv",
            "unload_after_inference", "use_int8_hubert",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")

        variant = self.roberta_variant.strip().lower()
        if variant not in {"fp32", "fp32-external", "fp32-split", "fp16", "int8"} and not re.fullmatch(
            r"int8-layers-[0-9]+(?:[-_][0-9]+)*", variant
        ):
            raise ValueError(f"Unsupported roberta_variant: {self.roberta_variant!r}")
        object.__setattr__(self, "roberta_variant", variant)

        for name, minimum in (
            ("ort_intra_op_threads", 1),
            ("character_cache_size", 1),
            ("reference_audio_cache_size", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")

    @property
    def release_voice_sessions(self) -> bool:
        """返回一次请求结束后是否应释放角色会话。"""
        return self.unload_after_inference or (
            self.low_memory_mode and self.roberta_variant != "fp32-split"
        )


_config: InferenceConfig | None = None
_config_lock = threading.Lock()


def _data_dir_from_env() -> Path:
    """读取资源根目录的兼容环境变量。"""
    return Path(os.getenv("GENIE_DATA_DIR", "./GenieData")).resolve()


def _resolve_config(overrides: dict[str, Any]) -> InferenceConfig:
    """将显式参数、兼容环境变量和默认值合并为不可变配置。"""
    def flag(name: str, env: str) -> bool:
        """兼容环境变量以字符串 1 表示启用，显式参数优先。"""
        return overrides[name] if name in overrides else os.getenv(env) == "1"

    data_dir = Path(overrides["data_dir"]).resolve() if "data_dir" in overrides else _data_dir_from_env()

    def path(name: str) -> Path:
        """从显式参数、环境变量或资源根目录解析子路径。"""
        if name in overrides:
            return Path(overrides[name])
        env, relative = _RESOURCE_PATHS[name]
        return Path(os.getenv(env, str(data_dir / relative)))

    def number(name: str, env: str, default: int) -> int:
        """读取线程数或缓存容量的显式值及兼容默认值。"""
        if name in overrides:
            return overrides[name]
        return int(os.getenv(env, str(default)))

    return InferenceConfig(
        data_dir=data_dir,
        chinese_g2p_dir=path("chinese_g2p_dir"),
        english_g2p_dir=path("english_g2p_dir"),
        hubert_model_dir=path("hubert_model_dir"),
        sv_model=path("sv_model"),
        roberta_model_dir=path("roberta_model_dir"),
        low_memory_mode=flag("low_memory_mode", "GENIE_LOW_MEMORY_MODE"),
        roberta_variant=overrides.get("roberta_variant", os.getenv("GENIE_ROBERTA_VARIANT", "fp32")),
        require_bert=flag("require_bert", "GENIE_REQUIRE_BERT"),
        ort_intra_op_threads=number("ort_intra_op_threads", "GENIE_ORT_INTRA_OP_THREADS", 4),
        gpt_append_kv=flag("gpt_append_kv", "GENIE_GPT_APPEND_KV"),
        unload_after_inference=flag("unload_after_inference", "GENIE_UNLOAD_AFTER_INFERENCE"),
        use_int8_hubert=flag("use_int8_hubert", "GENIE_USE_INT8_HUBERT"),
        character_cache_size=number("character_cache_size", "Max_Cached_Character_Models", 1),
        reference_audio_cache_size=number("reference_audio_cache_size", "Max_Cached_Reference_Audio", 1),
    )


def initialize(
    *,
    data_dir: str | os.PathLike[str] | None = None,
    chinese_g2p_dir: str | os.PathLike[str] | None = None,
    english_g2p_dir: str | os.PathLike[str] | None = None,
    hubert_model_dir: str | os.PathLike[str] | None = None,
    sv_model: str | os.PathLike[str] | None = None,
    roberta_model_dir: str | os.PathLike[str] | None = None,
    low_memory_mode: bool | None = None,
    roberta_variant: str | None = None,
    require_bert: bool | None = None,
    ort_intra_op_threads: int | None = None,
    gpt_append_kv: bool | None = None,
    unload_after_inference: bool | None = None,
    use_int8_hubert: bool | None = None,
    character_cache_size: int | None = None,
    reference_audio_cache_size: int | None = None,
) -> InferenceConfig:
    """初始化并固定进程级推理配置。

    省略的参数依次使用兼容环境变量和默认值。重复调用时，传入相同设置会
    返回原配置。更换配置需要重启进程或 Notebook 内核。

    参数：
        data_dir: GenieData 根目录。
        chinese_g2p_dir: 中文字词转音素资源目录。
        english_g2p_dir: 英文字词转音素资源目录。
        hubert_model_dir: 中文 HuBERT 模型及权重目录。
        sv_model: 说话人编码器 ONNX 文件。
        roberta_model_dir: RoBERTa 模型及 tokenizer 的首选目录。
        low_memory_mode: 是否错峰加载临时编码器和角色会话，并限制 ORT 内存。
        roberta_variant: RoBERTa 图变体，例如完整 FP32 分段图 fp32-split。
        require_bert: 中文路径无法加载 RoBERTa 时是否报错。
        ort_intra_op_threads: 每个 ORT 会话的算子内线程数。
        gpt_append_kv: 低内存 CPU 路径是否优先使用原地追加 KV 图。
        unload_after_inference: 是否在请求结束后释放角色会话。
        use_int8_hubert: 是否在 INT8 HuBERT 图存在时优先使用。
        character_cache_size: 角色会话缓存上限，至少为 1。
        reference_audio_cache_size: 参考特征缓存上限，设为 0 可禁用缓存。

    返回：
        当前进程的不可变推理配置。

    异常：
        ValueError: 模型变体、线程数或缓存容量无效。
        TypeError: 参数类型不符合要求。
        RuntimeError: 尝试更改已经固定的配置。
    """
    global _config
    overrides = {name: value for name, value in locals().items() if value is not None}
    with _config_lock:
        if _config is None:
            _config = _resolve_config(overrides)
        elif overrides and replace(_config, **overrides) != _config:
            raise RuntimeError("Genie-TTS is already initialized. Start a new process to use different settings.")
        return _config


def get_config() -> InferenceConfig:
    """返回当前进程的配置，尚未初始化时使用兼容默认值初始化。"""
    config = _config
    return config if config is not None else initialize()


def get_download_data_dir() -> Path:
    """返回资源下载目录，不触发模型推理配置的初始化。"""
    config = _config
    return config.data_dir if config is not None else _data_dir_from_env()
