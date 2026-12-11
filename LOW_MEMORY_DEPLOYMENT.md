# Genie-TTS 低内存 CPU 部署

这套配置用于固定参考音频、不同中文短句的连续合成。推理由 ONNX Runtime 执行。PyTorch 仅用于从原始 `.ckpt` / `.pth` 重新导出 ONNX 的独立转换环境。

## 在当前工作区试听

在 `D:\python\novel_tts` 启动现有内核：

```powershell
cd D:\python\novel_tts
.\.venv-genie\Scripts\python.exe -m notebook
```

打开 [Genie-TTS-试听.ipynb](../Genie-TTS-试听.ipynb)，选择 **Python (Genie-TTS)** 内核并运行全部单元格。默认使用 `genie_output/maid_quant_full` 和 `微调模型/女仆/audio/audio.wav`。预热后输入中文并合成，WAV 自动保存到 `outputs/notebook_tts`，界面显示首段延迟、合成用时、CPU 和内存。Notebook 的内存读数包含 Jupyter 内核开销。

## 配置独立推理环境

在本仓库根目录执行以下命令。把模型和 GenieData 复制到目标机器，按实际目录调整路径。项目默认安装 CPU 版 ONNX Runtime 1.22.1。

```powershell
uv venv --python 3.11 .venv-tts
.\.venv-tts\Scripts\Activate.ps1
uv pip install -e .
```

在加载角色前初始化：

```python
import genie_tts

genie_tts.initialize(
    data_dir=r"D:\TTS\GenieData",
    low_memory_mode=True,
    roberta_variant="fp32-split",
    require_bert=True,
    gpt_append_kv=True,
    ort_intra_op_threads=4,
    unload_after_inference=False,
    use_int8_hubert=False,
    character_cache_size=1,
    reference_audio_cache_size=1,
)
```

显式参数优先，其余设置在初始化时从原有环境变量或默认值读取。已有脚本可继续用环境变量，首次需要推理配置时会自动初始化。配置在当前进程中固定。修改初始化参数后，重启进程或 Notebook 内核。

共享播放器每次处理一个请求。播放或合成未完成时，再提交请求会收到忙碌错误，HTTP 接口返回 409。原始 PCM 按句返回，指定 WAV 路径时同时逐段写盘。

当前配置在多个请求之间保留角色会话和固定参考特征。设置 `unload_after_inference=True` 后，每次请求结束时释放角色会话，下次按需重载。可调用 `genie_tts.clear_reference_audio_cache()` 单独清除参考特征缓存。将 `gpt_append_kv` 设为 `False` 可在下一次启动时切回常规解码图。

## 从已转换的 ONNX 模型生成部署文件

工作区已经包含 ORT 1.22.1 和 1.32.0 两套 CPU 优化图。这些命令用于准备新角色或其他运行时版本。转换和推理应使用同一版 ORT。命令使用已转换的 ONNX 和配套的权重，运行时环境无需安装 torch。

```powershell
$voice = "D:\TTS\maid"
$genieData = "D:\TTS\GenieData"
$roberta = Join-Path $genieData "roberta-wwm-ext-large-onnx"
python -m genie_tts.Converter.quantize_t2s $voice --genie-data-dir $genieData --materialize-fp32-weights
python -m genie_tts.Converter.quantize_t2s $voice
python -m genie_tts.Converter.quantize_t2s $voice --roberta-model-dir $roberta --split-roberta --preoptimize-vits --preoptimize-int8-decoders --append-kv-cache
```

最后一步从 RoBERTa `model.onnx` 准备分段图；已有外置 FP32 图与权重时直接复用。部署时保留 `model_fp32_split.json`、各编号 ONNX 图、`model_fp32_external.bin` 和 tokenizer。角色目录保留原始导出和新增文件，包括匹配 ORT 版本的 GPT 共享权重 `t2s_int8_shared_cpu_ort_*.bin`、原地 KV 解码图和 FP32 声码器优化图及其外置权重。更新优化解码器后一起重新生成原地 KV 图。

转换工具也支持实验性 INT8 HuBERT、完整或部分层 INT8 RoBERTa。默认试听配置使用现有 HuBERT 和完整 FP32 中文 RoBERTa。

## 优化与验证范围

- RoBERTa 保持 FP32，运行时逐段打开 ONNX 会话。每个新中文请求都计算 BERT 特征；必需模式在资源加载失败时报告错误。
- 固定参考缓存复用音素、BERT、HuBERT 和说话人特征。V2ProPlus 冷启动先提取说话人特征，再加载角色模型。
- GPT 使用动态 INT8。首步和后续解码图共用一份约 75 MiB 的外置权重。后续解码通过 CPU I/O binding 原地追加 48 路 K/V，逐 token 解码用时中位数减少约 22%。
- 声码器保留 FP32。CPU 优化图预先生成，低内存会话关闭内存 arena、权重预打包和线程空转。
- 五条中文文本、两组固定种子的原地 KV 对照中，token、嵌入、K/V 和最终浮点波形均逐值一致，比较基准为常规 INT8 GPT。完整 FP32 RoBERTa 的分段和未分段特征另做过逐值对照。GPT INT8 与原始 FP32 GPT 的音质由代表性样本试听评估。

### Windows CPU 数据

Ryzen 7 7735H，4 个推理线程。固定参考、两句预热、12 条不同中文句子串行合成，预热后及合成结束后各空闲观测约 20 秒。表内内存为 MiB；工作集为驻留 RAM，私有提交为进程已提交的私有内存。

| 指标 | ORT 1.32.0 | ORT 1.22.1 |
| --- | ---: | ---: |
| 预热后空闲工作集 / 私有提交（中位数） | 738 / 833 | 732 / 1,010 |
| 热合成工作集 / 私有提交（采样峰值） | 887 / 901 | 886 / 1,162 |
| 整个进程工作集 / 私有提交（系统记录峰值） | 888 / 1,296 | 886 / 1,327 |
| 热合成首段延迟（中位数） | 2.40 秒 | 2.54 秒 |
| 热合成平均全机 CPU | 17.7% | 15.1% |

[ORT 1.32.0 分阶段数据](../outputs/short_sentence_benchmark/kv-steady-ort-1.32.0.json) · [ORT 1.22.1 分阶段数据](../outputs/short_sentence_benchmark/kv-steady-ort-1.22.1.json) · [音质对照](../outputs/short_sentence_benchmark/kv-append-ort-1.22.1-equivalence.json) · [六条短句试听](../outputs/short_sentence_benchmark/)

## 源码改动清单

对照 Genie-TTS 上游基线 `276da5c`。

| 文件 | 改动 |
| --- | --- |
| [Core/Config.py](src/genie_tts/Core/Config.py) | 在初始化时解析并固定推理配置。 |
| [ModelManager.py](src/genie_tts/ModelManager.py) | 管理角色注册、会话缓存及图文件选择。加载失败后保留角色注册以便重试。 |
| [Internal.py](src/genie_tts/Internal.py) | 注册参考音频，向 Python 和 HTTP 提供共用的流式合成入口。 |
| [Audio/ReferenceAudio.py](src/genie_tts/Audio/ReferenceAudio.py) | 固定参考缓存与失效标识，提取后释放参考编码会话。 |
| [GetPhonesAndBert.py](src/genie_tts/GetPhonesAndBert.py) | 接入分段 FP32 BERT，提供必需 BERT 模式。 |
| [Core/SplitRoberta.py](src/genie_tts/Core/SplitRoberta.py) | 新增 RoBERTa 分段会话执行。 |
| [Core/Inference.py](src/genie_tts/Core/Inference.py) | 统一编排 BERT、说话人特征和角色推理。低内存冷启动先完成临时编码再加载角色会话。 |
| [Core/AppendKVCache.py](src/genie_tts/Core/AppendKVCache.py) | 新增 CPU I/O binding 与可增长的原地 K/V 缓冲区。 |
| [Core/TTSPlayer.py](src/genie_tts/Core/TTSPlayer.py) | 以请求为单位管理后台合成、取消、播放和 WAV 写入。 |
| [Converter/quantize_t2s.py](src/genie_tts/Converter/quantize_t2s.py) | 新增权重展开、量化、分段及 CPU 优化图导出工具。 |
| [G2P/Chinese/ToneSandhi.py](src/genie_tts/G2P/Chinese/ToneSandhi.py) | 三声变调合并前检查空韵母。 |
| [GUI/ServerManager.py](src/genie_tts/GUI/ServerManager.py) | GUI 接入低内存推理路径。 |
| [Server.py](src/genie_tts/Server.py) | HTTP 请求复用 Python 合成入口，重叠请求返回 409。 |

本说明文件位于 Genie-TTS 仓库内。Notebook、模型资源、试听与测量数据位于外层工作区。
