"""组织文本特征提取、语义解码和声码器推理阶段。"""

import threading
from collections.abc import Generator, Iterator

import numpy as np
import onnxruntime as ort

from .AppendKVCache import AppendKVCache, KV_INDEX_INPUT
from .Config import get_config
from ..Audio.ReferenceAudio import ReferenceAudio, ReferenceInput
from ..GetPhonesAndBert import get_phones_and_bert
from ..ModelManager import GSVModel, model_manager

MAX_DECODE_STEPS = 500


def _prepare_text(text: str, language: str) -> tuple[np.ndarray, np.ndarray]:
    """按导出模型的句首标点约定生成音素序列和 BERT 特征。"""
    return get_phones_and_bert("。" + text, language=language)


class GENIE:
    """统一编排文本特征、T2S 和声码器推理。"""

    def __init__(self) -> None:
        """建立推理锁，避免同一进程并行装载多组大型模型会话。"""
        self._lock = threading.Lock()

    def synthesize(
        self,
        character_name: str,
        reference: ReferenceInput,
        sentences: list[str],
        cancelled: threading.Event | None = None,
    ) -> Generator[np.ndarray, None, None]:
        """按句生成 32 kHz 单声道浮点音频。

        character_name 用于查找已注册角色，reference 提供参考音频信息。
        cancelled 在文本准备和 GPT 解码期间生效。应耗尽或显式关闭生成器，
        以释放推理锁并执行配置指定的会话清理。
        """
        if sentences:
            with self._lock:
                yield from self._synthesize(character_name, reference, sentences, cancelled or threading.Event())

    def _synthesize(
        self,
        character_name: str,
        reference: ReferenceInput,
        sentences: list[str],
        cancelled: threading.Event,
    ) -> Iterator[np.ndarray]:
        """执行一条请求的资源准备、角色加载和逐句合成。"""
        if cancelled.is_set():
            return
        character = model_manager.get_character(character_name)
        if character is None:
            raise ValueError(f"Character {character_name!r} has not been loaded.")

        config = get_config()
        try:
            prompt_audio = reference.load()
            if config.low_memory_mode:
                features = []
                for sentence in sentences:
                    if cancelled.is_set():
                        return
                    features.append(_prepare_text(sentence, character.language))
                # 冷启动先完成参考编码，避免临时编码器与 GPT、VITS 同时占用内存。
                if character.prompt_encoder_path and not model_manager.is_loaded(character_name):
                    prompt_audio.get_global_embeddings(character.prompt_encoder_path)
            else:
                features = (_prepare_text(sentence, character.language) for sentence in sentences)

            model = model_manager.get(character_name, expected=character)
            if model is None:
                raise ValueError(f"Character {character_name!r} has not been loaded.")
            for text_features in features:
                if cancelled.is_set():
                    break
                audio = self._render(prompt_audio, model, text_features, cancelled)
                if audio is not None:
                    yield audio
        finally:
            if config.release_voice_sessions:
                model_manager.remove_character(character_name, expected=character)
            if config.unload_after_inference and not config.low_memory_mode:
                ReferenceAudio.clear_cache()
                model_manager.unload_roberta_model()

    def _render(
        self,
        prompt_audio: ReferenceAudio,
        model: GSVModel,
        text_features: tuple[np.ndarray, np.ndarray],
        cancelled: threading.Event,
    ) -> np.ndarray | None:
        """将一组文本特征转换为一段音频。"""
        text_seq, text_bert = text_features
        semantic_tokens = self.t2s_cpu(
            ref_seq=prompt_audio.phonemes_seq,
            ref_bert=prompt_audio.text_bert,
            text_seq=text_seq,
            text_bert=text_bert,
            ssl_content=prompt_audio.ssl_content,
            encoder=model.T2S_ENCODER,
            first_stage_decoder=model.T2S_FIRST_STAGE_DECODER,
            stage_decoder=model.T2S_STAGE_DECODER,
            cancelled=cancelled,
        )
        if semantic_tokens is None:
            return None

        eos_indices = np.where(semantic_tokens >= 1024)  # 剔除不合法的元素，例如 EOS Token。
        if len(eos_indices[0]) > 0:
            first_eos_index = eos_indices[-1][0]
            semantic_tokens = semantic_tokens[..., :first_eos_index]

        inputs = {"text_seq": text_seq, "pred_semantic": semantic_tokens}
        if model.PROMPT_ENCODER_PATH is None:
            inputs["ref_audio"] = prompt_audio.audio_32k
        else:
            ge, ge_advanced = prompt_audio.get_global_embeddings(model.PROMPT_ENCODER_PATH, model.PROMPT_ENCODER)
            inputs.update(ge=ge, ge_advanced=ge_advanced)
        return model.VITS.run(None, inputs)[0]

    def t2s_cpu(
            self,
            ref_seq: np.ndarray,
            ref_bert: np.ndarray,
            text_seq: np.ndarray,
            text_bert: np.ndarray,
            ssl_content: np.ndarray,
            encoder: ort.InferenceSession,
            first_stage_decoder: ort.InferenceSession,
            stage_decoder: ort.InferenceSession,
            cancelled: threading.Event,
    ) -> np.ndarray | None:
        """由音素、BERT 和 HuBERT 特征生成 VITS 所需的语义序列。

        首步解码生成历史 KV，后续按图签名选择常规解码或原地追加。检测到
        取消事件时返回 None。
        """
        x, prompts = encoder.run(
            None,
            {
                "ref_seq": ref_seq,
                "text_seq": text_seq,
                "ref_bert": ref_bert,
                "text_bert": text_bert,
                "ssl_content": ssl_content,
            },
        )

        # 首步解码生成循环解码所需的历史 KV。
        y, y_emb, *present_key_values = first_stage_decoder.run(
            None, {"x": x, "prompts": prompts}
        )

        # 原地追加图多出一个 KV 索引输入，其余图走普通 ONNX 推理。
        input_names = [inp.name for inp in stage_decoder.get_inputs()]
        append_cache = None
        if KV_INDEX_INPUT in input_names:
            append_cache = AppendKVCache(stage_decoder, present_key_values, MAX_DECODE_STEPS)
            present_key_values.clear()
        _step = 0
        for _step in range(MAX_DECODE_STEPS):
            if cancelled.is_set():
                return None
            if append_cache is None:
                input_feed = dict(zip(input_names, [y, y_emb, *present_key_values], strict=True))
                outputs = stage_decoder.run(None, input_feed)
                y, y_emb, stop_condition_tensor, *present_key_values = outputs
            else:
                y, y_emb, stop_condition_tensor = append_cache.step(y, y_emb)

            if stop_condition_tensor:
                break

        # 首轮即停止时，-0 取整个序列，沿用导出模型的切片和结尾 token 约定。
        y[0, -1] = 0
        return np.expand_dims(y[:, -_step:], axis=0)


tts_client: GENIE = GENIE()
