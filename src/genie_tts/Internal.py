"""提供角色管理、参考音频注册和同步及异步合成的 Python 接口。"""

import asyncio
import json
import logging
import os
import warnings
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from importlib import import_module
from os import PathLike
from pathlib import Path

from .Audio.ReferenceAudio import ReferenceAudio, ReferenceInput
from .Core.Config import get_config
from .Core.Resources import ensure_exists
from .Core.TTSPlayer import tts_player
from .ModelManager import model_manager
from .Utils.Language import normalize_language
from .PredefinedCharacter import download_chara, CHARA_LANG, CHARA_ALIAS_MAP

warnings.filterwarnings("ignore", category=UserWarning, module="jieba_fast._compat")
logging.basicConfig(level=logging.INFO, format="%(message)s", datefmt="[%X]")
logger = logging.getLogger(__name__)

# 这里只保存参考音频配置，特征存放在独立的 LRU 缓存中。
_reference_audios: dict[str, ReferenceInput] = {}
SUPPORTED_AUDIO_EXTS = {'.wav', '.flac', '.ogg', '.aiff', '.aif'}


def load_character(
        character_name: str,
        onnx_model_dir: str | PathLike[str],
        language: str,
) -> None:
    """从 ONNX 目录注册角色。

    character_name 为大小写不敏感的角色名，onnx_model_dir 为模型目录，
    language 为合成语言。低内存模式在首次合成时加载会话，常规模式立即加载。
    语言无效时抛出 ValueError，缺少资源或角色文件时抛出 FileNotFoundError。
    """
    language = normalize_language(language)
    if language not in ['Japanese', 'English', 'Chinese', 'Hybrid-Chinese-English', 'Korean']:
        raise ValueError('Unknown language')

    config = get_config()
    if language in ('Chinese', 'Hybrid-Chinese-English'):
        ensure_exists(config.chinese_g2p_dir, "Chinese_G2P_DIR")
    if language in ('English', 'Hybrid-Chinese-English'):
        ensure_exists(config.english_g2p_dir, "English_G2P_DIR")

    model_manager.load_character(
        character_name=character_name,
        model_dir=os.fspath(onnx_model_dir),
        language=language,
    )


def unload_character(
        character_name: str,
) -> None:
    """释放指定角色的推理会话。下次合成时可以从注册目录重新加载。"""
    model_manager.remove_character(
        character_name=character_name,
    )


def set_reference_audio(
        character_name: str,
        audio_path: str | PathLike[str],
        audio_text: str,
        language: str | None = None,
) -> None:
    """验证参考音频并将其配置关联到角色。

    参数：
        character_name: 大小写不敏感的角色名。
        audio_path: 参考音频文件路径。
        audio_text: 与参考音频对应的转写。
        language: 参考转写的语言。省略时使用角色注册的语言。

    特征提取成功后才替换原有配置。格式或语言无效时抛出 ValueError。
    """
    audio_path = Path(audio_path)

    # 检查文件后缀是否支持
    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTS:
        raise ValueError(
            f"Unsupported audio format {ext!r}. Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTS))}."
        )

    if language is None:
        character = model_manager.get_character(character_name)
        if character is None:
            raise ValueError('No language specified')
        language = character.language
    language = normalize_language(language)
    if language not in ['Japanese', 'English', 'Chinese', 'Hybrid-Chinese-English', 'Korean']:
        raise ValueError('Unknown language')

    reference = ReferenceInput(str(Path(audio_path).resolve()), audio_text, language)
    reference.load()
    _reference_audios[character_name.lower()] = reference


def get_reference_input(character_name: str) -> ReferenceInput:
    """取得角色的参考音频配置。尚未设置时抛出 ValueError。"""
    try:
        return _reference_audios[character_name.lower()]
    except KeyError as error:
        raise ValueError("Please call 'set_reference_audio' first to set the reference audio.") from error


async def tts_async(
        character_name: str,
        text: str,
        play: bool = False,
        split_sentence: bool = False,
        save_path: str | PathLike[str] | None = None,
) -> AsyncIterator[bytes]:
    """异步合成并逐段产出单声道 16 位小端 PCM 字节。

    参数：
        character_name: 已设置参考音频的角色名。
        text: 待合成文本。
        play: 是否同时在本机播放。
        split_sentence: 是否先按句切分文本，默认关闭。
        save_path: 可选的 WAV 写入路径。

    共享播放器忙碌时抛出 SynthesisBusyError。主动关闭已经开始迭代的音频流时会取消合成。
    """
    async with aclosing(start_tts_stream(character_name, text, play, split_sentence, save_path)) as audio:
        async for chunk in audio:
            yield chunk


def start_tts_stream(
    character_name: str,
    text: str,
    play: bool = False,
    split_sentence: bool = False,
    save_path: str | PathLike[str] | None = None,
) -> AsyncGenerator[bytes, None]:
    """提交共享播放器任务，并将后台回调桥接到当前事件循环。

    参数与 tts_async 一致。提交在返回前完成，调用方可在发送流式响应前处理忙碌或参数错误。
    """
    reference = get_reference_input(character_name)
    stream_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_chunk(chunk: bytes | None) -> None:
        """将工作线程产出的 PCM 或流结束标记放入异步队列。"""
        loop.call_soon_threadsafe(stream_queue.put_nowait, chunk)

    job = tts_player.submit(
        character_name, reference, text,
        play=play,
        split=split_sentence,
        save_path=Path(save_path) if save_path else None,
        on_chunk=on_chunk,
    )

    async def read_audio() -> AsyncGenerator[bytes, None]:
        """读取异步队列，在关闭时通知后台任务取消。"""
        try:
            while (chunk := await stream_queue.get()) is not None:
                yield chunk
            job.wait()
        finally:
            if not job.done.is_set():
                job.cancelled.set()
                await asyncio.to_thread(job.done.wait)

    return read_audio()


def tts(
        character_name: str,
        text: str,
        play: bool = False,
        split_sentence: bool = True,
        save_path: str | PathLike[str] | None = None,
) -> None:
    """同步合成，等待音频生成和 WAV 写入结束。

    参数与 tts_async 一致，默认按句切分。启用播放时，可调用
    wait_for_playback_done 等待扬声器播放完毕。
    """
    try:
        reference = get_reference_input(character_name)
    except ValueError as error:
        logger.error("%s", error)
        return

    job = tts_player.submit(
        character_name, reference, text,
        play=play,
        split=split_sentence,
        save_path=Path(save_path) if save_path else None,
    )
    job.wait()


def wait_for_playback_done() -> None:
    """等待当前共享播放器的合成、写入和播放结束。"""
    tts_player.wait_for_playback_done()


def stop() -> None:
    """请求停止当前共享播放器的合成和播放，等待前后台状态清理。"""
    tts_player.stop()


def convert_to_onnx(
        torch_ckpt_path: str | PathLike[str],
        torch_pth_path: str | PathLike[str],
        output_dir: str | PathLike[str],
) -> None:
    """将原始 GPT-SoVITS 检查点离线转换为 ONNX。

    torch_ckpt_path 是 T2S 的 .ckpt 文件，torch_pth_path 是 VITS 的 .pth 文件，
    output_dir 是输出目录。只在调用转换时检查 PyTorch 依赖。
    """
    try:
        import_module("torch")
    except ImportError:
        logger.error("❌ PyTorch is not installed. Please run `pip install torch` first.")
        return

    from .Converter.Converter import convert

    torch_ckpt_path = os.fspath(torch_ckpt_path)
    torch_pth_path = os.fspath(torch_pth_path)
    output_dir = os.fspath(output_dir)

    convert(
        torch_pth_path=torch_pth_path,
        torch_ckpt_path=torch_ckpt_path,
        output_dir=output_dir,
    )


def clear_reference_audio_cache() -> None:
    """清除缓存的参考特征。各角色登记的参考音频配置可继续使用。"""
    ReferenceAudio.clear_cache()


def load_predefined_character(character_name: str) -> None:
    """下载并注册内置角色，同时设置随角色提供的默认参考音频。"""
    character_name = character_name.lower().strip()
    if character_name not in CHARA_ALIAS_MAP:
        logger.error(f"No predefined character model found for {character_name}")
        return
    character_name = CHARA_ALIAS_MAP[character_name]

    save_path = download_chara(character_name)
    load_character(
        character_name=character_name,
        onnx_model_dir=os.path.join(save_path, 'tts_models'),
        language=CHARA_LANG[character_name],
    )

    with open(os.path.join(save_path, "prompt_wav.json"), "r", encoding="utf-8") as f:
        prompt_wav_dict: dict[str, dict[str, str]] = json.load(f)

    audio_text = prompt_wav_dict["Normal"]["text"]
    audio_path = os.path.join(save_path, "prompt_wav", prompt_wav_dict["Normal"]["wav"])
    set_reference_audio(character_name, audio_path, audio_text, CHARA_LANG[character_name])
