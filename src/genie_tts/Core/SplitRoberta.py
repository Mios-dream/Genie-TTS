"""按导出清单串行执行 RoBERTa 分段图。"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort


class SplitRoberta:
    """按分段清单顺序执行 FP32 RoBERTa。

    每个分段执行结束后释放其 ONNX Runtime 会话，再打开下一段。
    分段之间通过张量名传递中间结果。
    """

    def __init__(self, manifest: str | Path, options: ort.SessionOptions) -> None:
        """读取模型输入、最终输出和有序分段列表，并检查分段文件。"""
        manifest_path = Path(manifest)
        plan = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.input_names = plan["inputs"]
        self.output_names = plan["outputs"]
        self.parts = [manifest_path.with_name(name) for name in plan["parts"]]
        self.options = options
        if not self.parts or not all(path.is_file() for path in self.parts):
            raise FileNotFoundError(f"Incomplete RoBERTa partition manifest: {manifest_path}")

    def run(
        self, output_names: Sequence[str] | None, inputs: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        """按名称传入首段所需张量，按指定顺序返回结果。

        output_names 为空时返回清单声明的全部最终输出。
        """
        values = dict(inputs)
        for path in self.parts:
            session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"], sess_options=self.options,
            )
            feeds = {item.name: values[item.name] for item in session.get_inputs()}
            values.update(zip((item.name for item in session.get_outputs()), session.run(None, feeds), strict=True))
            del session
        return [values[name] for name in output_names or self.output_names]
