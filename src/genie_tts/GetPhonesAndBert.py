import numpy as np
import re
from typing import Tuple, Literal
from tokenizers import Encoding
from .Core.Config import get_config
from .Utils.Constants import BERT_FEATURE_DIM
from .ModelManager import model_manager
from .Core.SplitRoberta import SplitRoberta


def _build_roberta_inputs(encoded: Encoding, word2ph: list[int], input_names: set[str]) -> dict[str, np.ndarray]:
    """按 ONNX 模型导出的输入名组织 tokenizer 张量及可选的音素对齐张量。"""
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

    ort_inputs: dict[str, np.ndarray] = {}
    if "input_ids" in input_names:
        ort_inputs["input_ids"] = input_ids
    if "attention_mask" in input_names:
        ort_inputs["attention_mask"] = attention_mask
    if "token_type_ids" in input_names:
        ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
    if "repeats" in input_names:
        ort_inputs["repeats"] = np.array(word2ph, dtype=np.int64)
    return ort_inputs


# 不同的 RoBERTa ONNX 导出结果，可能直接返回 phone-level 特征，
# 也可能返回还需要按 word2ph 展开的 token-level 特征。
# 这里统一做一层归一化，保证下游中文路径行为稳定。
def _expand_roberta_output(text_bert: np.ndarray, word2ph: list[int], num_phones: int) -> np.ndarray:
    if text_bert.ndim == 3 and text_bert.shape[0] == 1:
        text_bert = text_bert[0]

    if text_bert.shape[0] == num_phones:
        return text_bert.astype(np.float32)

    if text_bert.shape[0] == len(word2ph) + 2:
        text_bert = text_bert[1:-1]

    if text_bert.shape[0] == len(word2ph):
        repeated = [
            np.repeat(text_bert[idx: idx + 1], repeats=count, axis=0)
            for idx, count in enumerate(word2ph)
        ]
        expanded = np.concatenate(repeated, axis=0)
        if expanded.shape[0] != num_phones:
            raise ValueError(
                f"Expanded RoBERTa features to {expanded.shape[0]} phones, expected {num_phones}"
            )
        return expanded.astype(np.float32)

    raise ValueError(
        "Unsupported RoBERTa output layout: "
        f"got first dimension {text_bert.shape[0]}, expected {num_phones} phones "
        f"or {len(word2ph)} / {len(word2ph) + 2} token features"
    )


def split_language(text: str) -> list[dict[Literal['language', 'content'], str]]:
    """
    从文本中提取中文和英文部分，返回一个包含语言和内容的列表。

    ### 参数:
    text (str): 输入的文本，包含中文和英文混合。

    ### 返回:
    list[dict[Literal['language', 'content'], str]]: 一个列表，每个元素是一个字典，包含语言（'chinese'或'english'）和对应的内容。
    """

    pattern_eng = re.compile(r"[a-zA-Z]+")
    split = re.split(pattern_eng, text)
    matches = pattern_eng.findall(text)

    assert len(matches) == len(split) - 1, "Mismatch between number of English matches and Chinese parts"

    result = []
    for i, part in enumerate(split):
        if part.strip():
            result.append({'language': 'chinese', 'content': part})
        if i < len(matches):
            result.append({'language': 'english', 'content': matches[i]})

    return result

def get_phones_and_bert(prompt_text: str, language: str = 'japanese') -> Tuple[np.ndarray, np.ndarray]:
    """获取 phones 序列和 bert 特征, 考虑混合语言问题"""


    # Auto-detect: Chinese G2P deletes all English letters via pattern_filter/pattern_eng,
    # causing empty phoneme output and random noise. Switch to hybrid mode.
    if language.lower() == 'chinese' and re.search(r'[a-zA-Z]', prompt_text):
        language = 'hybrid-chinese-english'

    if language.lower() == 'hybrid-chinese-english':
        split = split_language(prompt_text)

        list_phones = []
        list_berts = []

        for chunk in split:
            phones_seq, text_bert = _get_phones_and_bert_pure_lang(chunk['content'], chunk['language'])
            list_phones.append(phones_seq)
            list_berts.append(text_bert)

        phones_seq = np.concatenate(list_phones, axis=1)
        text_bert = np.concatenate(list_berts, axis=0)
    else:
        phones_seq, text_bert = _get_phones_and_bert_pure_lang(prompt_text, language)

    return phones_seq, text_bert

def _get_phones_and_bert_pure_lang(prompt_text: str, language: str = 'japanese') -> Tuple[np.ndarray, np.ndarray]:
    """生成单一语言的音素及对应文本特征，中文路径按配置使用 RoBERTa。"""

    if language.lower() == 'english':
        from .G2P.English.EnglishG2P import english_to_phones
        phones = english_to_phones(prompt_text)
        text_bert = np.zeros((len(phones), BERT_FEATURE_DIM), dtype=np.float32)
    elif language.lower() == 'chinese':
        from .G2P.Chinese.ChineseG2P import chinese_to_phones
        text_clean, _, phones, word2ph = chinese_to_phones(prompt_text)
        config = get_config()
        with model_manager.roberta_lock:
            if model_manager.load_roberta_model():
                # 不同导出可能接受 repeats，也可能需要在运行后展开到音素维度。
                try:
                    model = model_manager.roberta_model
                    input_names = set(model.input_names) if isinstance(model, SplitRoberta) else {
                        item.name for item in model.get_inputs()
                    }
                    encoded = model_manager.roberta_tokenizer.encode(text_clean)
                    ort_inputs = _build_roberta_inputs(encoded, word2ph, input_names)
                    outputs = model.run(None, ort_inputs)
                    text_bert = _expand_roberta_output(outputs[0], word2ph, len(phones))
                finally:
                    if config.low_memory_mode and not isinstance(
                        model_manager.roberta_model, SplitRoberta
                    ):
                        model_manager.unload_roberta_model()
            else:
                if config.require_bert:
                    raise RuntimeError("Chinese RoBERTa features were requested but the model could not be loaded.")
                text_bert = np.zeros((len(phones), BERT_FEATURE_DIM), dtype=np.float32)
    elif language.lower() == 'korean':
        from .G2P.Korean.KoreanG2P import korean_to_phones
        phones = korean_to_phones(prompt_text)
        text_bert = np.zeros((len(phones), BERT_FEATURE_DIM), dtype=np.float32)
    else:
        from .G2P.Japanese.JapaneseG2P import japanese_to_phones
        phones = japanese_to_phones(prompt_text)
        text_bert = np.zeros((len(phones), BERT_FEATURE_DIM), dtype=np.float32)

    phones_seq = np.array([phones], dtype=np.int64)
    return phones_seq, text_bert
