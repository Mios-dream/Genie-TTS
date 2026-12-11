"""为使用 ScatterND 的 GPT 解码图提供原地追加 KV 缓存。"""

import numpy as np
import onnxruntime as ort


KV_INDEX_INPUT = "genie_kv_index"


class AppendKVCache:
    """管理追加 KV 解码图的 CPU 原地缓冲区。

    解码图通过 ScatterND 把最新的 KV 写回输入缓冲区。输入和输出绑定到
    同一块内存后，每个 token 不需要重新复制已经生成的历史 KV。
    """

    def __init__(
        self,
        session: ort.InferenceSession,
        past: list[np.ndarray],
        max_steps: int,
    ) -> None:
        """以首步解码器的历史 KV 初始化缓冲区。

        session 使用追加 KV 图，past 按该图的 KV 输入顺序排列，第 0 轴为历史长度。
        max_steps 是可追加的最大 token 数。索引数组的地址固定，值随解码步更新。
        """
        self._session = session
        self._binding = session.io_binding()
        inputs = [item.name for item in session.get_inputs() if item.name != KV_INDEX_INPUT]
        outputs = [item.name for item in session.get_outputs()]
        self._token_inputs = inputs[:2]
        self._token_outputs = outputs[:3]
        self._cache_names = list(zip(inputs[2:], outputs[3:], strict=True))
        self._length = past[0].shape[0]
        self._max_length = self._length + max_steps
        self._buffers = np.empty(
            (len(past), self._length + min(64, max_steps), *past[0].shape[1:]),
            dtype=past[0].dtype,
        )
        for buffer, value in zip(self._buffers, past, strict=True):
            buffer[:self._length] = value
        self._index = np.empty((1, 1), dtype=np.int64)
        self._binding.bind_cpu_input(KV_INDEX_INPUT, self._index)

    def step(self, y: np.ndarray, embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """执行一轮解码并返回更新后的语义序列、嵌入和停止标记。

        达到 max_steps 后继续调用会抛出 RuntimeError，防止绑定超出缓冲区。
        """
        if self._length >= self._max_length:
            raise RuntimeError("Append-KV cache reached its decoding limit.")
        binding = self._binding
        # ORT 会保留上一步的输出形状。每一步都需要绑定当前的序列长度。
        binding.clear_binding_outputs()
        if self._length == self._buffers.shape[1]:
            binding.clear_binding_inputs()
            capacity = min(self._max_length, self._length * 2)
            new_buffers = np.empty(
                (len(self._buffers), capacity, *self._buffers.shape[2:]),
                dtype=self._buffers.dtype,
            )
            new_buffers[:, :self._length] = self._buffers
            self._buffers = new_buffers
            binding.bind_cpu_input(KV_INDEX_INPUT, self._index)

        self._index[0, 0] = self._length
        binding.bind_cpu_input(self._token_inputs[0], y)
        binding.bind_cpu_input(self._token_inputs[1], embedding)
        for name in self._token_outputs:
            binding.bind_output(name, "cpu")

        # 输入和输出共享指针。ScatterND 先写入预留的最后一行，随后下游节点读取新序列。
        shape = (self._length + 1, *self._buffers.shape[2:])
        for (input_name, output_name), buffer in zip(self._cache_names, self._buffers, strict=True):
            address = buffer.ctypes.data
            binding.bind_input(input_name, "cpu", 0, buffer.dtype.type, shape, address)
            binding.bind_output(output_name, "cpu", 0, buffer.dtype.type, shape, address)

        self._session.run_with_iobinding(binding)
        tokens, embeddings, stop = binding.get_outputs()[:3]
        self._length += 1
        return tokens.numpy(), embeddings.numpy(), stop.numpy()
