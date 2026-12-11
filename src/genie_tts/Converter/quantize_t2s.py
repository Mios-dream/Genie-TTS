"""离线生成 INT8 和 CPU 优化 ONNX 图。量化、外置权重和分段使用已导出的 ONNX 模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import onnx
import onnxruntime
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnx.utils import Extractor
from onnx.external_data_helper import set_external_data

from ..ModelManager import GSVModelFile, create_session_options
from ..Core.AppendKVCache import KV_INDEX_INPUT


DECODERS = (
    (GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32, GSVModelFile.T2S_FIRST_STAGE_DECODER_INT8),
    (GSVModelFile.T2S_STAGE_DECODER_FP32, GSVModelFile.T2S_STAGE_DECODER_INT8),
)
SHARED_WEIGHTS = GSVModelFile.T2S_DECODER_WEIGHT_FP16

FP16_WEIGHT_PAIRS = (
    ("vits_fp32.onnx", "vits_fp16.bin", "vits_fp32.bin"),
    ("prompt_encoder_fp32.onnx", "prompt_encoder_fp16.bin", "prompt_encoder_fp32.bin"),
    ("t2s_first_stage_decoder_fp32.onnx", SHARED_WEIGHTS, "t2s_shared_fp32.bin"),
    ("t2s_stage_decoder_fp32.onnx", SHARED_WEIGHTS, "t2s_shared_fp32.bin"),
)


def materialize_fp32_weights(model_path: Path, fp16_path: Path, output_path: Path) -> Path:
    """分块将精简的 FP16 权重恢复为 ONNX 图引用的 FP32 外置文件。

    model_path 提供外置文件名，fp16_path 为源权重，output_path 为目标路径。
    转换完成后原子替换目标文件，返回目标路径。
    """
    model = onnx.load_model(model_path, load_external_data=False)
    external_locations = {
        entry.value
        for tensor in model.graph.initializer
        if tensor.data_location == onnx.TensorProto.EXTERNAL
        for entry in tensor.external_data
        if entry.key == "location"
    }
    if output_path.name not in external_locations:
        raise ValueError(f"{model_path} does not reference external data file {output_path.name}")
    if not fp16_path.is_file():
        raise FileNotFoundError(fp16_path)
    if fp16_path.stat().st_size % 2:
        raise ValueError(f"FP16 weight file has an odd byte length: {fp16_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    values_per_chunk = 8 * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="genie-fp32-", dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with fp16_path.open("rb") as source, temporary_path.open("wb") as target:
            while True:
                chunk = np.fromfile(source, dtype=np.float16, count=values_per_chunk)
                if chunk.size == 0:
                    break
                chunk.astype(np.float32).tofile(target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, output_path)
    return output_path


def materialize_fp32_weight_files(model_dir: str | os.PathLike[str]) -> list[Path]:
    """为角色生成缺失或过期的 FP32 外置权重，并返回本次写入的文件。"""
    model_dir = Path(model_dir).resolve()
    created: list[Path] = []
    for model_name, fp16_name, fp32_name in FP16_WEIGHT_PAIRS:
        model_path = model_dir / model_name
        fp16_path = model_dir / fp16_name
        if model_path.is_file() and fp16_path.is_file():
            output_path = model_dir / fp32_name
            if not output_path.is_file() or output_path.stat().st_mtime < fp16_path.stat().st_mtime:
                created.append(materialize_fp32_weights(model_path, fp16_path, output_path))
    return created


def materialize_hubert_fp32_weights(genie_data_dir: str | os.PathLike[str]) -> Path:
    """展开 GenieData 内 HuBERT 的 FP16 权重，并返回 FP32 文件路径。"""
    hubert_dir = Path(genie_data_dir).resolve() / "chinese-hubert-base"
    return materialize_fp32_weights(
        hubert_dir / "chinese-hubert-base.onnx",
        hubert_dir / "chinese-hubert-base_weights_fp16.bin",
        hubert_dir / "chinese-hubert-base_weights.bin",
    )


def _assemble_fp32_model(
    model_path: Path,
    fp16_weights_path: Path,
    external_file_name: str,
) -> onnx.ModelProto:
    """按 ONNX 图中记录的 FP32 字节偏移，从 FP16 权重取值并内联到模型。"""
    model = onnx.load_model(model_path, load_external_data=False)
    weights = np.fromfile(fp16_weights_path, dtype=np.float16)

    for tensor in model.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue

        external_data = {entry.key: entry.value for entry in tensor.external_data}
        if external_data.get("location") != external_file_name:
            raise ValueError(f"Unexpected external weights for initializer {tensor.name}")

        start = int(external_data["offset"]) // 4
        count = int(external_data["length"]) // 4
        tensor.raw_data = weights[start:start + count].astype(np.float32).tobytes()
        tensor.ClearField("external_data")
        tensor.data_location = onnx.TensorProto.DEFAULT

    return model


def _quantize_dynamic_model(
    model: onnx.ModelProto | Path,
    output_path: Path,
    temp_dir: Path,
    nodes_to_quantize: list[str] | None = None,
) -> None:
    """预处理 ONNX 图，并对选定 MatMul 和 Gemm 节点执行逐通道动态 INT8 量化。

    nodes_to_quantize 为 None 时量化全部符合条件的节点，中间文件写入 temp_dir。
    """
    preprocessed_path = temp_dir / f"{output_path.stem}.preprocessed.onnx"
    quant_pre_process(model, preprocessed_path, skip_symbolic_shape=True)
    del model

    quantize_dynamic(
        preprocessed_path,
        output_path,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_quantize=nodes_to_quantize,
        per_channel=True,
        weight_type=QuantType.QInt8,
    )


def _validate_model(model_path: Path) -> None:
    """尝试在 CPU 上创建 ONNX Runtime 会话，以验证生成的模型可加载。"""
    session = onnxruntime.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
        sess_options=create_session_options(),
    )
    del session


def quantize_t2s_decoders(model_dir: str | os.PathLike[str]) -> list[Path]:
    """从角色原始图和 FP16 共享权重生成两个 INT8 解码图。

    首步图和循环图都通过会话加载验证后才写入角色目录，返回两份输出路径。
    """
    model_dir = Path(model_dir).resolve()
    weights_path = model_dir / SHARED_WEIGHTS
    if not weights_path.is_file():
        raise FileNotFoundError(f"GPT shared weights were not found: {weights_path}")

    for source_name, _ in DECODERS:
        if not (model_dir / source_name).is_file():
            raise FileNotFoundError(f"GPT decoder was not found: {model_dir / source_name}")

    output_paths: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="genie-int8-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        for source_name, output_name in DECODERS:
            model = _assemble_fp32_model(model_dir / source_name, weights_path, "t2s_shared_fp32.bin")
            quantized_path = temp_dir / output_name
            _quantize_dynamic_model(model, quantized_path, temp_dir)
            _validate_model(quantized_path)
            output_paths.append(model_dir / output_name)
        for temp_path, output_path in zip(
            (temp_dir / name for _, name in DECODERS),
            output_paths,
            strict=True,
        ):
            shutil.copy2(temp_path, output_path)

    return output_paths


def quantize_hubert_model(genie_data_dir: str | os.PathLike[str]) -> Path:
    """生成降低参考特征提取峰值的可选 INT8 HuBERT 图，并返回路径。"""
    hubert_dir = Path(genie_data_dir).resolve() / "chinese-hubert-base"
    model_path = hubert_dir / "chinese-hubert-base.onnx"
    fp16_weights_path = hubert_dir / "chinese-hubert-base_weights_fp16.bin"
    output_path = hubert_dir / "chinese-hubert-base_int8.onnx"
    if not model_path.is_file() or not fp16_weights_path.is_file():
        raise FileNotFoundError(f"HuBERT ONNX model and FP16 weights were not found under {hubert_dir}")

    with tempfile.TemporaryDirectory(prefix="genie-hubert-int8-", dir=hubert_dir) as temp_name:
        temp_dir = Path(temp_name)
        model = _assemble_fp32_model(model_path, fp16_weights_path, "chinese-hubert-base_weights.bin")
        quantized_path = temp_dir / output_path.name
        _quantize_dynamic_model(model, quantized_path, temp_dir)
        _validate_model(quantized_path)
        shutil.copy2(quantized_path, output_path)

    return output_path


def quantize_roberta_model(
    model_dir: str | os.PathLike[str],
    layers: Sequence[int] | None = None,
) -> Path:
    """为指定目录中的 RoBERTa 生成 INT8 图，返回输出路径。

    layers 指定从零开始的编码层编号。省略或传入空序列时量化全图中符合条件的节点。
    """
    model_dir = Path(model_dir).resolve()
    source_path = model_dir / "model.onnx"
    if layers:
        layer_numbers = sorted(set(layers))
        suffix = "_".join(str(layer) for layer in layer_numbers)
        output_path = model_dir / f"model_int8_layers_{suffix}.onnx"
    else:
        layer_numbers = []
        output_path = model_dir / "model_int8.onnx"
    if not source_path.is_file():
        raise FileNotFoundError(f"RoBERTa ONNX model was not found: {source_path}")

    with tempfile.TemporaryDirectory(prefix="genie-roberta-int8-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        quantized_path = temp_dir / output_path.name
        nodes_to_quantize = None
        if layer_numbers:
            model = onnx.load_model(source_path, load_external_data=False)
            available_layers = {
                int(node.name.split("/layer.", 1)[1].split("/", 1)[0])
                for node in model.graph.node
                if "/layer." in node.name and node.op_type in {"MatMul", "Gemm"}
            }
            missing_layers = sorted(set(layer_numbers) - available_layers)
            if missing_layers:
                raise ValueError(
                    f"RoBERTa ONNX model does not contain encoder layers {missing_layers}"
                )
            layer_prefixes = tuple(f"/model/bert/encoder/layer.{layer}/" for layer in layer_numbers)
            nodes_to_quantize = [
                node.name
                for node in model.graph.node
                if node.name.startswith(layer_prefixes) and node.op_type in {"MatMul", "Gemm"}
            ]
            if not nodes_to_quantize:
                raise ValueError(f"No quantizable RoBERTa nodes found for layers {layer_numbers}")
            _quantize_dynamic_model(source_path, quantized_path, temp_dir, nodes_to_quantize)
        else:
            _quantize_dynamic_model(source_path, quantized_path, temp_dir)
        _validate_model(quantized_path)
        shutil.copy2(quantized_path, output_path)

    return output_path


def externalize_roberta_weights(model_dir: str | os.PathLike[str]) -> Path:
    """将 RoBERTa 的大张量外置到单一权重文件，保留 FP32 精度并返回图路径。"""
    model_dir = Path(model_dir).resolve()
    source = model_dir / "model.onnx"
    output = model_dir / "model_fp32_external.onnx"
    weights = "model_fp32_external.bin"
    with tempfile.TemporaryDirectory(prefix="genie-roberta-external-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        model = onnx.load_model(source)
        onnx.save_model(
            model, temp_dir / output.name, save_as_external_data=True,
            all_tensors_to_one_file=True, location=weights, size_threshold=4096,
        )
        os.replace(temp_dir / weights, model_dir / weights)
        os.replace(temp_dir / output.name, output)
    return output


def split_roberta_model(model_dir: str | os.PathLike[str]) -> Path:
    """按嵌入层和每三个编码层的输出切分 FP32 RoBERTa 图。

    分段共用原有外置权重。函数返回记录输入、输出和分段顺序的 JSON 清单路径。
    """
    model_dir = Path(model_dir).resolve()
    source = model_dir / "model_fp32_external.onnx"
    if not source.is_file() or not (model_dir / "model_fp32_external.bin").is_file():
        externalize_roberta_weights(model_dir)
    model = onnx.load_model(source, load_external_data=False)
    groups = {}
    for node in model.graph.node:
        match = re.fullmatch(r"/model/bert/encoder/layer\.(\d+)/output/LayerNorm/LayerNormalization", node.name)
        if match:
            groups[int(match[1])] = node.output[0]
    if not groups or sorted(groups) != list(range(len(groups))):
        raise ValueError(f"Unsupported RoBERTa layer layout: {source}")
    embedding = "/model/bert/embeddings/LayerNorm/LayerNormalization_output_0"
    mask = "/model/bert/Mul_output_0"
    # 首段产生嵌入和可复用的注意力掩码，之后以每三个编码层为一组切分。
    boundaries = [embedding, *(groups[index] for index in range(2, len(groups) - 1, 3))]
    inputs = [item.name for item in model.graph.input]
    outputs = [item.name for item in model.graph.output]
    extractor = Extractor(model)
    manifest = model_dir / "model_fp32_split.json"
    with tempfile.TemporaryDirectory(prefix="genie-bert-split-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        parts = []
        for index in range(len(boundaries) + 1):
            part_inputs = inputs if index == 0 else [boundaries[index - 1], mask]
            part_outputs = [boundaries[index]] if index < len(boundaries) else outputs.copy()
            if index == 0:
                part_outputs.append(mask)
            part = extractor.extract_model(part_inputs, part_outputs)
            name = f"model_fp32_split_{index:02d}.onnx"
            onnx.save_model(part, temp_dir / name)
            parts.append(name)
        plan = {"inputs": inputs, "outputs": outputs, "parts": parts}
        (temp_dir / manifest.name).write_text(json.dumps(plan, indent=2), encoding="utf-8")
        for name in parts:
            os.replace(temp_dir / name, model_dir / name)
        os.replace(temp_dir / manifest.name, manifest)
    return manifest


def preoptimize_vits(model_dir: str | os.PathLike[str]) -> Path:
    """生成适配当前 ORT 版本的 CPU 声码器优化图和配套权重，返回图路径。"""
    model_dir = Path(model_dir).resolve()
    source = model_dir / GSVModelFile.VITS_FP32
    if not (model_dir / GSVModelFile.VITS_WEIGHT_FP32).is_file():
        materialize_fp32_weights(
            source, model_dir / GSVModelFile.VITS_WEIGHT_FP16, model_dir / GSVModelFile.VITS_WEIGHT_FP32,
        )
    output = model_dir / GSVModelFile.preoptimized_vits_name()
    weights = output.with_suffix(".bin").name
    with tempfile.TemporaryDirectory(prefix="genie-vits-cpu-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        options = create_session_options()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.optimized_model_filepath = str(temp_dir / output.name)
        options.add_session_config_entry("session.optimized_model_external_initializers_file_name", weights)
        options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "4096")
        onnxruntime.InferenceSession(str(source), providers=["CPUExecutionProvider"], sess_options=options)
        os.replace(temp_dir / weights, model_dir / weights)
        os.replace(temp_dir / output.name, output)
    return output


def preoptimize_int8_decoders(model_dir: str | os.PathLike[str]) -> list[Path]:
    """为两阶段 INT8 解码图生成 CPU 优化版本，并返回图路径。

    按字节长度和 SHA-256 值去重外置张量，两份图引用同一个权重文件。
    """
    model_dir = Path(model_dir).resolve()
    weights_name = GSVModelFile.preoptimized_decoder_weights()
    intervals: dict[tuple[int, bytes], int] = {}
    outputs = []
    with tempfile.TemporaryDirectory(prefix="genie-gpt-cpu-", dir=model_dir) as temp_name:
        temp_dir = Path(temp_name)
        with (temp_dir / weights_name).open("wb") as weights:
            for _, int8_name in DECODERS:
                source = model_dir / int8_name
                if not source.is_file():
                    raise FileNotFoundError(f"Create the INT8 decoder first: {source}")
                optimized = temp_dir / "optimized.onnx"
                options = create_session_options()
                options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                options.optimized_model_filepath = str(optimized)
                onnxruntime.InferenceSession(str(source), providers=["CPUExecutionProvider"], sess_options=options)
                graph = onnx.load_model(optimized)
                for tensor in graph.graph.initializer:
                    data = tensor.raw_data
                    if len(data) < 4096:
                        continue
                    key = (len(data), hashlib.sha256(data).digest())
                    if key not in intervals:
                        intervals[key] = weights.tell()
                        weights.write(data)
                    set_external_data(tensor, weights_name, offset=intervals[key], length=len(data))
                    tensor.ClearField("raw_data")
                output = model_dir / GSVModelFile.preoptimized_decoder_name(int8_name)
                onnx.save_model(graph, temp_dir / output.name)
                outputs.append(output)
        os.replace(temp_dir / weights_name, model_dir / weights_name)
        for output in outputs:
            os.replace(temp_dir / output.name, output)
    return outputs


def export_append_kv_decoder(model_dir: str | os.PathLike[str]) -> Path:
    """将循环解码图沿序列轴的 KV 拼接改为 ScatterND 写入，返回新图路径。

    生成前校验图签名、KV 张量形状及拼接节点的消费关系。运行时须为新一行预留空间，
    并将每对 KV 输入与输出绑定到同一 CPU 缓冲区。
    """
    model_dir = Path(model_dir).resolve()
    source = model_dir / GSVModelFile.preoptimized_decoder_name(GSVModelFile.T2S_STAGE_DECODER_INT8)
    weights = model_dir / GSVModelFile.preoptimized_decoder_weights()
    if not source.is_file() or not weights.is_file():
        raise FileNotFoundError("Run --preoptimize-int8-decoders before --append-kv-cache.")
    model = onnx.load_model(source, load_external_data=False)
    graph = model.graph
    inputs = graph.input[2:]
    outputs = graph.output[3:]
    cache_inputs = [item.name for item in inputs]
    cache_outputs = [item.name for item in outputs]
    if (
        [item.name for item in graph.input[:2]] != ["iy", "iy_emb"]
        or [item.name for item in graph.output[:3]] != ["y", "y_emb", "stop_condition_tensor"]
        or not cache_inputs
        or len(cache_inputs) != len(cache_outputs)
        or any(not re.fullmatch(r"past_[kv]_layer_\d+", name) for name in cache_inputs)
        or cache_outputs != ["present_" + name[5:] for name in cache_inputs]
    ):
        raise ValueError(f"Unsupported GPT decoder inputs or outputs: {source}")

    cache_shape = inputs[0].type.tensor_type.shape.dim[1:]
    for value in (*inputs, *outputs):
        tensor = value.type.tensor_type
        dims = tensor.shape.dim
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or len(dims) != 3 or dims[0].HasField("dim_value")
            or dims[1:] != cache_shape
            or any(dim.dim_value <= 0 for dim in dims[1:])
        ):
            raise ValueError(f"Unsupported KV tensor type or shape for {value.name} in {source}")

    producer = {name: node for node in graph.node for name in node.output}
    consumers = {name: 0 for name in cache_inputs}
    for node in graph.node:
        for name in node.input:
            if name in consumers:
                consumers[name] += 1

    # 只有独占历史 KV 的拼接节点可以原地写入，其他布局可能仍需读取旧缓冲。
    for past, present in zip(cache_inputs, cache_outputs, strict=True):
        node = producer.get(present)
        if (
            node is None or node.domain or node.op_type != "Concat"
            or len(node.input) != 2 or node.input[0] != past or len(node.output) != 1
            or len(node.attribute) != 1 or node.attribute[0].name != "axis"
            or onnx.helper.get_attribute_value(node.attribute[0]) != 0
            or consumers[past] != 1
        ):
            raise ValueError(f"Expected an exclusive axis-0 KV concatenation for {present} in {source}")
        update = node.input[1]
        node.op_type = "ScatterND"
        del node.attribute[:]
        node.input[1:] = [KV_INDEX_INPUT, update]
    graph.input.append(onnx.helper.make_tensor_value_info(KV_INDEX_INPUT, onnx.TensorProto.INT64, [1, 1]))

    output = model_dir / GSVModelFile.append_kv_decoder_name()
    with tempfile.TemporaryDirectory(prefix="genie-gpt-append-", dir=model_dir) as temp_name:
        temporary = Path(temp_name) / output.name
        onnx.save_model(model, temporary)
        os.replace(temporary, output)
    return output


def main() -> None:
    """解析命令行参数，并按依赖顺序生成请求的部署产物。"""
    parser = argparse.ArgumentParser(
        description="Create INT8 Genie-TTS models without requiring PyTorch."
    )
    parser.add_argument("model_dir", help="Directory containing Genie-TTS ONNX models and FP16 weight files")
    parser.add_argument(
        "--genie-data-dir",
        help="Also quantize chinese-hubert-base under this GenieData directory",
    )
    parser.add_argument(
        "--roberta-model-dir",
        help="Also quantize model.onnx in this Chinese RoBERTa model directory",
    )
    parser.add_argument(
        "--roberta-quantized-layers",
        help="Quantize only these comma-separated RoBERTa encoder layers, such as 10,11",
    )
    parser.add_argument(
        "--roberta-only",
        action="store_true",
        help="Skip GPT and HuBERT quantization when only creating a RoBERTa variant",
    )
    parser.add_argument(
        "--externalize-roberta-weights",
        action="store_true",
        help="Export the FP32 RoBERTa graph with external weights without quantizing it",
    )
    parser.add_argument(
        "--preoptimize-vits",
        action="store_true",
        help="Save a CPU-optimized FP32 vocoder graph for this ONNX Runtime version",
    )
    parser.add_argument(
        "--split-roberta",
        action="store_true",
        help="Partition the external FP32 RoBERTa graph for sequential CPU execution",
    )
    parser.add_argument(
        "--preoptimize-int8-decoders",
        action="store_true",
        help="Save CPU-optimized INT8 decoder graphs with a shared weight file",
    )
    parser.add_argument(
        "--append-kv-cache",
        action="store_true",
        help="Export a CPU decoder that appends each token to its KV buffers in place",
    )
    parser.add_argument(
        "--materialize-fp32-weights",
        action="store_true",
        help="Expand FP16 external weights to disk for lower runtime peak memory",
    )
    args = parser.parse_args()

    if (args.externalize_roberta_weights or args.split_roberta) and not args.roberta_model_dir:
        parser.error("--externalize-roberta-weights and --split-roberta require --roberta-model-dir")
    if args.materialize_fp32_weights:
        for path in materialize_fp32_weight_files(args.model_dir):
            print(f"Created {path}")
        if args.genie_data_dir:
            print(f"Created {materialize_hubert_fp32_weights(args.genie_data_dir)}")
    if args.preoptimize_vits:
        print(f"Created {preoptimize_vits(args.model_dir)}")
    if args.preoptimize_int8_decoders:
        for path in preoptimize_int8_decoders(args.model_dir):
            print(f"Created {path}")
    if args.append_kv_cache:
        print(f"Created {export_append_kv_decoder(args.model_dir)}")
    run_quantization = not (
        args.materialize_fp32_weights or args.roberta_only
        or args.externalize_roberta_weights or args.preoptimize_vits or args.split_roberta
        or args.preoptimize_int8_decoders or args.append_kv_cache
    )
    if run_quantization:
        for path in quantize_t2s_decoders(args.model_dir):
            print(f"Created {path}")
    if args.genie_data_dir and run_quantization:
        print(f"Created {quantize_hubert_model(args.genie_data_dir)}")
    if args.externalize_roberta_weights:
        print(f"Created {externalize_roberta_weights(args.roberta_model_dir)}")
    if args.split_roberta:
        print(f"Created {split_roberta_model(args.roberta_model_dir)}")
    elif args.roberta_model_dir and not args.externalize_roberta_weights:
        layers = (
            [int(value.strip()) for value in args.roberta_quantized_layers.split(",")]
            if args.roberta_quantized_layers
            else None
        )
        print(f"Created {quantize_roberta_model(args.roberta_model_dir, layers=layers)}")


if __name__ == "__main__":
    main()
