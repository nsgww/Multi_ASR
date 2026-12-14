"""sherpa-onnx streaming Paraformer 在线识别适配层。

与仓库现有的 FunAsrParaformerRecognizer（funasr_onnx 库）不同，本适配层使用
sherpa-onnx 的 ``OnlineRecognizer.from_paraformer``，模型目录布局为
``tokens.txt`` + ``encoder*.onnx`` + ``decoder*.onnx``。

``vad_driven=True``：Paraformer 没有可靠的内置端点，断句交给 pipeline 的
Silero VAD。get_result() 在本版本 sherpa-onnx 返回的是累积全文字符串，
因此不需要句尾 flush；VAD 断句后直接取累积文本，再 create_stream 换新流。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

from multi_stream_asr.models import AudioFrame, OnlineRecognition

_logger = logging.getLogger(__name__)

T = TypeVar("T")


class SherpaParaformerRecognizer:
    vad_driven = True
    model_name = "paraformer"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 1,
        sample_rate: int = 16000,
        feature_dim: int = 80,
        provider: str = "cpu",
        encoder_file: str = "encoder.int8.onnx",
        decoder_file: str = "decoder.int8.onnx",
    ) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is required for SherpaParaformerRecognizer"
            ) from exc

        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        model_path = Path(model_dir)
        tokens = self._require_file(model_path / "tokens.txt")
        encoder = self._pick_model(model_path, encoder_file, "encoder")
        decoder = self._pick_model(model_path, decoder_file, "decoder")

        def create() -> Any:
            return sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                num_threads=num_threads,
                sample_rate=sample_rate,
                feature_dim=feature_dim,
                enable_endpoint_detection=False,
                decoding_method="greedy_search",
                provider=provider,
            )

        self._recognizer = self._call(create)
        self._stream = self._call(self._recognizer.create_stream)
        _logger.info(
            "sherpa Paraformer 加载完成: encoder=%s decoder=%s provider=%s",
            encoder.name, decoder.name, provider,
        )

    def _call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            return fn()

    def start_run_sync(self) -> None:
        self._call(self._reset_stream)

    async def start_run(self) -> None:
        self.start_run_sync()

    def _reset_stream(self) -> None:
        self._stream = self._recognizer.create_stream()

    def _text(self) -> str:
        result = self._recognizer.get_result(self._stream)
        raw = result.text if hasattr(result, "text") else str(result)
        return raw.strip()

    def accept_sync(self, frame: AudioFrame) -> OnlineRecognition | None:
        if frame.is_finish:
            return None

        def work() -> OnlineRecognition:
            self._stream.accept_waveform(self._sample_rate, frame.pcm)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            return OnlineRecognition(
                stream_id=frame.stream_id,
                sentence_id=0,
                revision=0,
                text=self._text(),
                timestamp_ms=frame.timestamp_ms,
                is_endpoint=False,
            )

        return self._call(work)

    async def accept(self, frame: AudioFrame) -> OnlineRecognition | None:
        return self.accept_sync(frame)

    def reset_sync(self) -> None:
        # create_stream 换新流：paraformer 复用 stream 会累积上一句状态。
        self._call(self._reset_stream)

    async def reset(self) -> None:
        self.reset_sync()

    async def close(self) -> None:
        def work() -> None:
            self._recognizer = None
            self._stream = None

        self._call(work)

    @staticmethod
    def _require_file(path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f"required file not found: {path}")
        return path

    @staticmethod
    def _pick_model(model_path: Path, preferred: str, stem: str) -> Path:
        wanted = model_path / preferred
        if wanted.is_file():
            return wanted
        candidates = sorted(model_path.glob(f"*{stem}*.onnx"))
        if candidates:
            _logger.warning(
                "preferred %s not found; falling back to %s", preferred, candidates[0]
            )
            return candidates[0]
        raise FileNotFoundError(f"required file not found: {model_path}/{preferred}")
