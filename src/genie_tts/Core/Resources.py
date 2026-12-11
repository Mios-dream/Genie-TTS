import os
from huggingface_hub import snapshot_download

from .Config import get_download_data_dir


GENIE_DATA_REPO_ID = "High-Logic/Genie"
ROBERTA_REPO_ID = "litagin/chinese-roberta-wwm-ext-large-onnx"
ROBERTA_DIRNAME = "roberta-wwm-ext-large-onnx"

def _resolve_roberta_download(model_variant: str) -> tuple[str, list[str]]:
    """返回所选 RoBERTa 精度的模型名和下载文件列表。"""
    variant = model_variant.lower().strip()
    if variant not in {"fp32", "fp16"}:
        raise ValueError(f"Unsupported roberta model_variant: {model_variant!r}")

    model_file = "model.onnx" if variant == "fp32" else "model_fp16.onnx"
    return model_file, [model_file, "tokenizer.json"]


def download_roberta_data(model_variant: str = "fp32") -> str:
    """将可选的 FP32 或 FP16 中文 RoBERTa 下载到资源目录，返回本地路径。"""
    model_file, allow_patterns = _resolve_roberta_download(model_variant)
    target_dir = str(get_download_data_dir() / ROBERTA_DIRNAME)

    print(
        f"Downloading Chinese RoBERTa ({model_variant}) to {target_dir}. "
        "This may take a while."
    )
    os.makedirs(target_dir, exist_ok=True)
    snapshot_download(
        repo_id=ROBERTA_REPO_ID,
        repo_type="model",
        allow_patterns=allow_patterns,
        local_dir=target_dir,
        local_dir_use_symlinks=True,
    )
    print(f"Chinese RoBERTa downloaded successfully: {os.path.join(target_dir, model_file)}")
    return target_dir


def download_genie_data() -> None:
    """下载基础 GenieData 资源和可选的中文 RoBERTa。"""
    print("🚀 Starting download Genie-TTS resources… This may take a few moments. ⏳")
    snapshot_download(
        repo_id=GENIE_DATA_REPO_ID,
        repo_type="model",
        allow_patterns="GenieData/*",
        local_dir=".",
        local_dir_use_symlinks=True,  # 软链接
    )
    # 在这里顺带下载 Chinese RoBERTa，确保走内置资源下载流程的用户
    # 也能拿到中文韵律修复所需的资源。
    download_roberta_data()
    print("✅ Genie-TTS resources downloaded successfully.")


def ensure_exists(path: str | os.PathLike[str], name: str) -> None:
    """检查所需资源是否存在，缺失时提示下载或配置资源目录。"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required directory or file '{name}' was not found at: {path}\n"
            "Download the pretrained models with genie_tts.download_genie_data(), "
            "or pass their location to genie_tts.initialize(data_dir=...)."
        )
