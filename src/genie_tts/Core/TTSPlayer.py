"""在后台合成音频，并按请求执行播放、流式回调和 WAV 写入。"""

import logging
import queue
import threading
import wave
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path

from .Inference import tts_client
from ..Audio.ReferenceAudio import ReferenceInput
from ..Utils.TextSplitter import TextSplitter

logger = logging.getLogger(__name__)
SAMPLE_RATE = 32000


class SynthesisBusyError(RuntimeError):
    """共享播放器仍在合成或播放上一条请求。"""


@dataclass(slots=True)
class SynthesisJob:
    """记录一条请求的状态。

    done 表示合成及 WAV 写入完成，playback_done 表示播放结束或未启用播放。
    error 保存后台合成错误，供调用者在等待时获取。
    """
    cancelled: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    playback_done: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None

    def wait(self) -> None:
        """等待合成和写入结束，若后台出错则抛出保存的异常。"""
        self.done.wait()
        if self.error is not None:
            raise self.error


class TTSPlayer:
    """在同一播放器内串行处理合成与播放请求。"""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        """设置输出采样率并初始化任务状态。"""
        self.sample_rate = sample_rate
        self._splitter = TextSplitter()
        self._lock = threading.Lock()
        self._job: SynthesisJob | None = None

    def submit(
        self,
        character: str,
        reference: ReferenceInput,
        text: str,
        *,
        play: bool = False,
        split: bool = False,
        save_path: str | Path | None = None,
        on_chunk: Callable[[bytes | None], None] | None = None,
    ) -> SynthesisJob:
        """提交后台合成请求并返回任务句柄。

        参数：
            character: 已注册的角色名。
            reference: 角色的参考音频路径、转写和语言。
            text: 待合成文本。
            play: 是否在本机播放音频。
            split: 是否先按句切分文本。
            save_path: 可选的 WAV 保存路径。
            on_chunk: 在合成线程内接收 PCM 数据的回调，收到 None 表示结束。

        异常：
            SynthesisBusyError: 上一条请求仍在合成或播放。
        """
        sentences = self._splitter.split(text.strip()) if split else ([text] if text else [])
        with self._lock:
            previous = self._job
            if previous is not None and not (previous.done.is_set() and previous.playback_done.is_set()):
                raise SynthesisBusyError("Genie-TTS is busy. Wait for the current synthesis or playback to finish.")
            job = SynthesisJob()
            worker = threading.Thread(
                target=self._run,
                args=(job, character, reference, sentences, play, save_path, on_chunk),
                daemon=True,
            )
            worker.start()
            self._job = job
            return job

    def _run(
        self,
        job: SynthesisJob,
        character: str,
        reference: ReferenceInput,
        sentences: list[str],
        play: bool,
        save_path: str | Path | None,
        on_chunk: Callable[[bytes | None], None] | None,
    ) -> None:
        """逐段分发音频，结束时通知播放线程与流式消费者。"""
        playback = None
        audio_stream = tts_client.synthesize(character, reference, sentences, job.cancelled)
        try:
            if play:
                audio_queue = queue.Queue()
                threading.Thread(target=self._play, args=(job, audio_queue), daemon=True).start()
                playback = audio_queue

            with closing(audio_stream), ExitStack() as files:
                wav = None
                for audio in audio_stream:
                    if playback is not None and not job.playback_done.is_set():
                        playback.put(audio)
                    # 首个音频段到达后再创建文件，避免空请求生成空 WAV。
                    if save_path is not None and wav is None:
                        path = Path(save_path)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        wav = files.enter_context(wave.open(str(path), "wb"))
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(self.sample_rate)
                    if wav is not None or on_chunk is not None:
                        pcm = (audio.squeeze() * 32767).astype("<i2").tobytes()
                        if wav is not None:
                            wav.writeframesraw(pcm)
                        if on_chunk is not None:
                            on_chunk(pcm)
        except Exception as error:
            logger.exception("Synthesis failed for %s", character)
            job.error = RuntimeError(f"Synthesis failed for {character!r}: {error}")
        finally:
            if playback is not None:
                playback.put(None)
            job.done.set()
            if playback is None:
                job.playback_done.set()
            if on_chunk is not None:
                on_chunk(None)

    def _play(self, job: SynthesisJob, audio_queue: queue.Queue) -> None:
        """消费播放队列，收到结束标记或取消信号后关闭音频流。"""
        try:
            import sounddevice as sd

            with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
                while not job.cancelled.is_set():
                    audio = audio_queue.get()
                    if audio is None or job.cancelled.is_set():
                        break
                    stream.write(audio.squeeze())
        except Exception:
            logger.exception("Audio playback failed")
        finally:
            job.playback_done.set()

    def stop(self) -> None:
        """请求取消当前任务，并等待合成和播放完成清理。"""
        with self._lock:
            job = self._job
        if job:
            job.cancelled.set()
            job.done.wait()
            job.playback_done.wait()

    def wait_for_tts_completion(self) -> None:
        """等待当前合成与 WAV 写入结束。"""
        with self._lock:
            job = self._job
        if job:
            job.wait()

    def wait_for_playback_done(self) -> None:
        """等待当前合成、写入和播放全部结束。"""
        with self._lock:
            job = self._job
        if job:
            job.playback_done.wait()
            job.wait()


tts_player = TTSPlayer()
