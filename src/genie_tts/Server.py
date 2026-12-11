"""将 Genie-TTS 的角色管理与合成接口暴露为 HTTP 端点。"""

import asyncio

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .Core.TTSPlayer import SynthesisBusyError
from .Internal import (
    clear_reference_audio_cache,
    load_character,
    set_reference_audio,
    stop,
    start_tts_stream,
    unload_character,
)

app = FastAPI()


class CharacterPayload(BaseModel):
    """注册请求中的角色名、服务端模型路径和合成语言。"""
    character_name: str
    onnx_model_dir: str
    language: str


class UnloadCharacterPayload(BaseModel):
    """指定需要释放会话的角色。"""
    character_name: str


class ReferenceAudioPayload(BaseModel):
    """参考音频请求中的服务端文件路径、转写和语言。"""
    character_name: str
    audio_path: str
    audio_text: str
    language: str


class TTSPayload(BaseModel):
    """合成请求中的角色、文本、分句开关及可选的服务端输出路径。"""
    character_name: str
    text: str
    split_sentence: bool = False
    save_path: str | None = None


@app.post("/load_character")
def load_character_endpoint(payload: CharacterPayload):
    """注册角色并返回操作状态。"""
    try:
        load_character(payload.character_name, payload.onnx_model_dir, payload.language)
        return {"status": "success", "message": f"Character '{payload.character_name}' loaded."}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/unload_character")
def unload_character_endpoint(payload: UnloadCharacterPayload):
    """释放角色会话并保留其注册信息。"""
    try:
        unload_character(payload.character_name)
        return {"status": "success", "message": f"Character '{payload.character_name}' unloaded."}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/set_reference_audio")
def set_reference_audio_endpoint(payload: ReferenceAudioPayload):
    """验证并设置角色的参考音频，文件不存在或参数无效时返回 400。"""
    try:
        set_reference_audio(payload.character_name, payload.audio_path, payload.audio_text, payload.language)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"status": "success", "message": f"Reference audio for '{payload.character_name}' set."}


@app.post("/tts")
async def tts_endpoint(payload: TTSPayload):
    """流式返回合成的 PCM 数据，缺少参考音频时返回 404，播放器忙碌时返回 409。

    沿用现有 audio/wav 响应头。需要 WAV 文件头时可通过 save_path 将结果写到服务端。
    """
    try:
        audio = start_tts_stream(
            payload.character_name,
            payload.text,
            split_sentence=payload.split_sentence,
            save_path=payload.save_path,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except SynthesisBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    return StreamingResponse(audio, media_type="audio/wav")


@app.post("/stop")
async def stop_endpoint():
    """在线程池中请求停止当前任务，避免阻塞事件循环。"""
    try:
        await asyncio.to_thread(stop)
        return {"status": "success", "message": "TTS stopped."}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/clear_reference_audio_cache")
def clear_reference_audio_cache_endpoint():
    """清空参考特征缓存，下一次合成按需提取。"""
    try:
        clear_reference_audio_cache()
        return {"status": "success", "message": "Reference audio cache cleared."}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


def start_server(host: str = "127.0.0.1", port: int = 8000, workers: int = 1) -> None:
    """启动 Uvicorn 并阻塞至服务退出。

    host 和 port 指定监听地址，workers 原样传递给 Uvicorn。
    当前入口直接传入应用实例，使用默认的单进程模式。
    """
    uvicorn.run(app, host=host, port=port, workers=workers)


if __name__ == "__main__":
    start_server(host="0.0.0.0", port=8000, workers=1)
