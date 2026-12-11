from PySide6.QtCore import Signal, QThread

from ..Internal import get_reference_input, load_character, set_reference_audio
from ..Core.Inference import tts_client
from ..Core.TTSPlayer import SAMPLE_RATE


class InferenceWorker(QThread):
    """在 Qt 后台线程执行角色注册、参考音频设置或单句合成。"""
    finished = Signal(bool, str, object)  # success, message, data

    def __init__(self, request_data: dict, mode: str):
        """保存 GUI 提交的请求参数与操作模式。"""
        super().__init__()
        self.req: dict = request_data
        self.mode: str = mode

    def run(self) -> None:
        """调用共享推理入口，并通过 finished 信号返回状态和音频数据。"""
        try:
            if self.mode == 'load_character':
                load_character(
                    character_name=self.req['character_name'],
                    onnx_model_dir=self.req['onnx_model_dir'],
                    language=self.req['language'],
                )
                self.finished.emit(True, "导入角色完成", None)

            elif self.mode == 'set_reference_audio':
                set_reference_audio(
                    character_name=self.req['character_name'],
                    audio_path=self.req['audio_path'],
                    audio_text=self.req['audio_text'],
                    language=self.req['language'],
                )
                self.finished.emit(True, "设置参考音频完成", None)

            elif self.mode == 'tts':
                character = self.req['character_name']
                reference = get_reference_input(character)
                audio = [chunk.squeeze() for chunk in tts_client.synthesize(character, reference, [self.req['text']])]
                if not audio:
                    raise RuntimeError("推理未返回音频")
                self.finished.emit(True, "推理完成", {"sample_rate": SAMPLE_RATE, "audio_list": audio})

        except Exception as e:
            self.finished.emit(False, f"请求异常: {str(e)}", None)
