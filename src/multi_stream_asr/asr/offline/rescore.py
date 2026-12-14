"""SenseVoice 二遍重识别：VAD 切出的原始 PCM 重新识别后替换流式草稿。"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
import numpy as np

from multi_stream_asr.asr.offline.sense_voice import SenseVoiceRecognizer
from multi_stream_asr.config import RescoreConfig

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RescoreResult:
    text: str
    elapsed_ms: float
    fallback: bool = False


class OfflineRescoreRecognizer:
    """把同步 SenseVoiceRecognizer 包成 pipeline 用的异步二遍识别器。"""

    def __init__(self, config: RescoreConfig) -> None:
        self._config = config
        self._recognizer = SenseVoiceRecognizer(
            config.model_dir,
            language=config.language,
            use_itn=config.use_itn,
            num_threads=config.num_threads,
            provider=config.provider,
        )

    async def warmup(self) -> None:
        """在 lane 加载时提前加载模型，避免首句识别多等数秒。"""
        await asyncio.to_thread(self._recognizer.warmup)

    async def recognize(
        self, *, pcm: np.ndarray, prompt: str = ""
    ) -> RescoreResult:
        fallback = RescoreResult(text=prompt, elapsed_ms=0.0, fallback=True)
        if pcm is None or np.asarray(pcm).size == 0:
            return fallback
        started = time.perf_counter()
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(self._recognizer.recognize, np.asarray(pcm)),
                timeout=self._config.timeout_ms / 1000.0,
            )
        except Exception as exc:
            _logger.warning("SenseVoice rescore failed (%s); fallback", exc)
            return fallback
        elapsed = (time.perf_counter() - started) * 1000.0
        text = (text or "").strip()
        if not text:
            return fallback
        return RescoreResult(text=text, elapsed_ms=elapsed)

    async def close(self) -> None:
        self._recognizer.close()
