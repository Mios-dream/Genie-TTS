"""提取和缓存固定参考音频的文本、内容及说话人特征。"""

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr
from onnxruntime import InferenceSession

from .Audio import load_audio
from ..Core.Config import get_config
from ..GetPhonesAndBert import get_phones_and_bert
from ..ModelManager import model_manager
from ..Utils.Utils import LRUCacheDict


@dataclass(frozen=True, slots=True)
class ReferenceInput:
    """记录参考音频路径、转写和语言，供合成时按需取得特征。"""
    path: str
    text: str
    language: str

    def load(self) -> "ReferenceAudio":
        """加载参考音频，并复用同一进程中的缓存结果。"""
        return ReferenceAudio.load(self.path, self.text, self.language)


class ReferenceAudio:
    """保存参考音频的 G2P、BERT、HuBERT 和说话人特征。"""

    _prompt_cache: LRUCacheDict | None = None
    _cache_lock = threading.Lock()

    @classmethod
    def load(cls, prompt_wav: str, prompt_text: str, language: str) -> "ReferenceAudio":
        """按绝对路径、文件大小、修改时间、转写和语言查找或创建参考特征。

        缓存未命中时持锁完成提取，避免并发加载多个 HuBERT 会话。
        文件不存在时抛出 FileNotFoundError。
        """
        path = Path(prompt_wav).resolve()
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns, prompt_text, language)
        with cls._cache_lock:
            if cls._prompt_cache is None:
                cls._prompt_cache = LRUCacheDict(capacity=get_config().reference_audio_cache_size)
            if key not in cls._prompt_cache:
                audio = cls(str(path), prompt_text, language)
                cls._prompt_cache[key] = audio
                return audio
            return cls._prompt_cache[key]

    def __init__(self, prompt_wav: str, prompt_text: str, language: str) -> None:
        """读取音频并提取可在多句合成中复用的特征。"""
        self.phonemes_seq, self.text_bert = get_phones_and_bert(prompt_text, language=language)
        audio = load_audio(audio_path=prompt_wav, target_sampling_rate=32000)
        self.audio_32k = np.expand_dims(audio, axis=0)
        self.audio_16k = np.expand_dims(soxr.resample(audio, 32000, 16000, quality="hq"), axis=0)
        self.ssl_content = model_manager.load_cn_hubert().run(None, {"input_values": self.audio_16k})[0]
        self._embedding_lock = threading.Lock()
        self._embeddings: tuple[tuple, tuple[np.ndarray, np.ndarray]] | None = None

    @classmethod
    def clear_cache(cls) -> None:
        """清空参考音频缓存。"""
        with cls._cache_lock:
            if cls._prompt_cache is not None:
                cls._prompt_cache.clear()

    def get_global_embeddings(
        self, prompt_encoder_path: str | Path, prompt_encoder: InferenceSession | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回参考编码器生成的普通和增强全局说话人特征。

        缓存以编码图及权重的文件状态为依据。若未传入 prompt_encoder，
        则在缓存未命中时临时打开会话。
        """
        embedding_key = model_manager.prompt_encoder_key(prompt_encoder_path)
        with self._embedding_lock:
            if self._embeddings and self._embeddings[0] == embedding_key:
                return self._embeddings[1]

            sv_emb = model_manager.load_sv_model().run(None, {"waveform": self.audio_16k})[0]

            if prompt_encoder is None:
                prompt_encoder = model_manager.load_prompt_encoder(prompt_encoder_path)
            ge, ge_advanced = prompt_encoder.run(
                None,
                {
                    "ref_audio": self.audio_32k,
                    "sv_emb": sv_emb,
                },
            )
            embeddings = (ge, ge_advanced)
            self._embeddings = (embedding_key, embeddings)
            return embeddings
