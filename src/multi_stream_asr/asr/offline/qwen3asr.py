from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
import re
import time
import wave
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import numpy as np

from multi_stream_asr.asr.hotwords import (
    extract_matched_hotwords,
    select_relevant_hotwords,
)
from multi_stream_asr.asr.offline.base import OfflineRecognitionResult
from multi_stream_asr.config import SharedQwenConfig

_logger = logging.getLogger(__name__)

QWEN_USER_PROMPT = "language Chinese<asr_text>"
QWEN_MAX_TOKENS = 256
QWEN_MIN_TOKENS = 32
QWEN_TOKENS_PER_SECOND = 10.0
QWEN_TOKENS_MARGIN = 24
MAX_ERROR_RESPONSE_BYTES = 64 * 1024

HOTWORDS_PROMPT_PREFIX = "热词："
# 模型偶尔会把热词提示语整句"回声"进转写结果（含中英文冒号、有/无句号），需要剥掉
_HOTWORDS_ECHO_RE = re.compile(r"热词[：:][^。\n]*[。]?")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>\n]{1,32}\|>")
_LANG_LEAK_RE = re.compile(r"^\s*language\s+[A-Za-z]+\s*", re.IGNORECASE)
_CJK_INTER_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_CJK_PUNCT_SPACE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff])\s+(?=[，。？！、：；])|(?<=[，。？！、：；])\s+(?=[\u4e00-\u9fff])"
)
_DUP_PUNCT_RE = re.compile(r"([，。？！、：；,.?!;])\1+")
_DEGEN_REPEAT_RE = re.compile(r"(.)\1{9,}|(.{2,12}?)\2{5,}")
_CLEAN_ALNUM_CJK_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]")

# 繁转简（0.6B/1.7B 校正模型简繁输出不稳定时的兜底；opencc 为可选依赖，
# 未安装时保持原样不报错）
try:
    from opencc import OpenCC

    _t2s = OpenCC("t2s").convert
except Exception:  # noqa: BLE401
    _t2s = None


def resolve_qwen_user_prompt() -> str:
    """根据 QWEN_LANGUAGE 构造基础 ASR 提示；默认保持 language Chinese<asr_text>。"""
    lang = os.getenv("QWEN_LANGUAGE", "Chinese").strip()
    if not lang or lang.lower() == "auto":
        return "<asr_text>"
    return f"language {lang}<asr_text>"


def build_hotwords_user_prompt(hotwords: tuple[str, ...]) -> str:
    """构造带热词引导的 user 文本。

    注意：SMT ASR 服务（llama-server --smt-multi-asr）会丢弃 system 消息
    （2026-08-04 实测），只能走 user 文本前缀；且 1.7B 对"可能出现的专有名词："长格式会返回空/幻觉，
    必须用"热词："简式（2026-08-04 提示词矩阵实验结论）。
    """
    return f"{HOTWORDS_PROMPT_PREFIX}{'、'.join(hotwords)}。" + resolve_qwen_user_prompt()


def strip_hotwords_echo(text: str, fallback: str = "") -> str:
    """剥掉转写结果中回声的热词提示语；剥完为空时回退到 fallback。"""
    if not text or ("热词：" not in text and "热词:" not in text):
        return text
    stripped = _HOTWORDS_ECHO_RE.sub("", text).strip()
    return stripped if stripped else fallback


def normalize_qwen_text(text: str) -> str:
    """轻量后处理：去除残余控制标记、汉字间异常空格、重复标点并统一繁转简。"""
    if not text:
        return ""
    cleaned = _SPECIAL_TOKEN_RE.sub("", text)
    cleaned = _LANG_LEAK_RE.sub("", cleaned)
    cleaned = _CJK_INTER_SPACE_RE.sub("", cleaned)
    cleaned = _CJK_PUNCT_SPACE_RE.sub("", cleaned)
    cleaned = _DUP_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = cleaned.strip()
    if _t2s and cleaned:
        cleaned = _t2s(cleaned)
    return cleaned


def prepare_qwen_audio(
    pcm: np.ndarray,
    *,
    sample_rate: int = 16000,
    min_trim_silence_s: float = 0.40,
    pad_seconds: float = 0.25,
    low_peak_threshold: float = 0.15,
    noise_peak_floor: float = 0.003,
    target_peak: float = 0.45,
    max_gain: float = 6.0,
) -> np.ndarray:
    """对送入 Qwen3-ASR 的音频段做首尾长静音修剪与温和远场电平归一化。

    - 仅当首端或尾端存在超过 min_trim_silence_s 的低能静音时才修剪，并保留
      pad_seconds 柔和保护边界，避免切掉辅音起音或轻声尾音；
    - 仅当峰值落入 (noise_peak_floor, low_peak_threshold) 时温和放大至 target_peak
      （上限 max_gain），防止远场小声漏字同时绝不放大纯底噪。
    """
    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    if os.getenv("QWEN_AUDIO_PREPROCESS", "1").strip().lower() in ("0", "false", "no", "off"):
        return audio

    peak = float(np.max(np.abs(audio)))
    if not math.isfinite(peak) or peak < noise_peak_floor:
        return audio

    frame_len = max(1, int(sample_rate * 0.02))  # 20ms
    n_frames = audio.size // frame_len
    if n_frames >= 10:
        usable = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(usable * usable, axis=1))
        thresh = max(0.003, peak * 0.03)
        active = np.flatnonzero(rms >= thresh)
        if active.size > 0:
            first_sample = int(active[0]) * frame_len
            last_sample = int(active[-1] + 1) * frame_len
            min_trim = int(min_trim_silence_s * sample_rate)
            pad = int(pad_seconds * sample_rate)
            start = max(0, first_sample - pad) if first_sample > min_trim else 0
            tail_sil = audio.size - last_sample
            end = min(audio.size, last_sample + pad) if tail_sil > min_trim else audio.size
            if end > start and (start > 0 or end < audio.size):
                audio = audio[start:end]

    trimmed_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if noise_peak_floor <= trimmed_peak < low_peak_threshold:
        gain = min(max_gain, target_peak / trimmed_peak)
        if gain > 1.05:
            audio = np.clip(audio * gain, -0.99, 0.99).astype(np.float32, copy=False)
    return audio


def _is_suspect_with_hotwords(
    text: str,
    *,
    prompt: str,
    audio_seconds: float,
) -> bool:
    """带热词输出若为空、重复退化或严重吞字，触发无热词重试挽回。"""
    if not text:
        return True
    if _DEGEN_REPEAT_RE.search(text) is not None:
        return True
    prompt_clean = _CLEAN_ALNUM_CJK_RE.sub("", prompt)
    text_clean = _CLEAN_ALNUM_CJK_RE.sub("", text)
    if (
        audio_seconds >= 1.5
        and len(prompt_clean) >= 8
        and len(text_clean) < max(2, int(len(prompt_clean) * 0.25))
    ):
        return True
    return False


SHARED_TIMING_FIELDS = {
    "queue_ms",
    "encode_ms",
    "prefill_ms",
    "decode_ms",
    "total_ms",
}


@dataclass(frozen=True)
class QwenRequestFailure:
    category: str
    error_type: str
    message: str
    method: str
    url: str
    timeout_ms: int
    audio_seconds: float
    sample_count: int
    status_code: int | None = None
    response_body: str | None = None
    response_body_truncated: bool = False

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


class QwenRequestError(RuntimeError):
    def __init__(self, failure: QwenRequestFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


def _bounded_response_body(response: httpx.Response) -> tuple[str, bool]:
    content = response.content
    truncated = len(content) > MAX_ERROR_RESPONSE_BYTES
    decoded = content[:MAX_ERROR_RESPONSE_BYTES].decode("utf-8", errors="replace")
    encoded = decoded.encode("utf-8")
    if len(encoded) > MAX_ERROR_RESPONSE_BYTES:
        truncated = True
        decoded = encoded[:MAX_ERROR_RESPONSE_BYTES].decode("utf-8", errors="ignore")
    return decoded, truncated


def encode_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    array = np.asarray(pcm, dtype=np.float32)
    clipped = np.clip(array, -1.0, 0.999969)
    pcm16 = (clipped * 32768.0).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return buffer.getvalue()


def encode_wav_base64(pcm: np.ndarray, sample_rate: int = 16000) -> str:
    return base64.b64encode(encode_wav_bytes(pcm, sample_rate=sample_rate)).decode("ascii")


def compute_qwen_max_tokens(
    audio_seconds: float,
    base_max_tokens: int = QWEN_MAX_TOKENS,
) -> int:
    """按音频时长动态收紧解码上限，防止短音频退化复读把共享 slot 占满。"""
    cap = max(1, int(base_max_tokens))
    if not math.isfinite(audio_seconds) or audio_seconds <= 0.0:
        return min(cap, QWEN_MIN_TOKENS)
    estimated = int(math.ceil(audio_seconds * QWEN_TOKENS_PER_SECOND)) + QWEN_TOKENS_MARGIN
    return min(cap, max(QWEN_MIN_TOKENS, estimated))


def build_chat_request(
    pcm: np.ndarray,
    max_tokens: int | None = None,
    hotwords: tuple[str, ...] = (),
) -> dict[str, Any]:
    user_text = (
        build_hotwords_user_prompt(hotwords) if hotwords else resolve_qwen_user_prompt()
    )
    if max_tokens is None:
        audio_seconds = float(np.asarray(pcm).size) / 16000.0
        resolved_max_tokens = compute_qwen_max_tokens(audio_seconds)
    else:
        resolved_max_tokens = max_tokens
    return {
        "model": "qwen3-asr",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": encode_wav_base64(pcm),
                            "format": "wav",
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": resolved_max_tokens,
    }


def parse_timings(payload: dict[str, Any]) -> dict[str, float] | None:
    raw = payload.get("multi_asr_timings")
    if not isinstance(raw, dict):
        return None
    timings = {
        key: float(value)
        for key, value in raw.items()
        if key in SHARED_TIMING_FIELDS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    return timings or None


def clean_qwen_text(payload: dict) -> str:
    text: object | None = None

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                text = message.get("content")

    if text is None:
        text = payload.get("content")
    if text is None:
        text = payload.get("text")
    if not isinstance(text, str):
        raise RuntimeError("missing recognized text in qwen3-asr response")

    cleaned = text
    start_tag = "<asr_text>"
    end_tag = "</asr_text>"

    start_index = cleaned.find(start_tag)
    if start_index != -1:
        cleaned = cleaned[start_index + len(start_tag) :]

    end_index = cleaned.find(end_tag)
    if end_index != -1:
        cleaned = cleaned[:end_index]

    cleaned = cleaned.strip()
    return cleaned


class Qwen3AsrClient:
    def __init__(
        self,
        *,
        shared: SharedQwenConfig,
        hotwords: tuple[str, ...] = (),
        hotwords_top_k: int = int(os.getenv("QWEN_HOTWORDS_TOP_K", "12")),
        hotwords_inline_threshold: int = int(
            os.getenv("QWEN_HOTWORDS_MAX_INLINE", "16")
        ),
    ) -> None:
        self._base_url = f"http://{shared.host}:{shared.port}"
        self._request_timeout_ms = shared.request_timeout_ms
        self._hotwords = tuple(hotwords)
        self._recent_hotwords: tuple[str, ...] = ()
        self._hotwords_top_k = max(1, int(hotwords_top_k))
        self._hotwords_inline_threshold = max(1, int(hotwords_inline_threshold))
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                )
            )
        return self._client

    async def recognize(self, pcm: np.ndarray, prompt: str) -> OfflineRecognitionResult:
        prepared_pcm = prepare_qwen_audio(pcm)
        audio_seconds = float(prepared_pcm.size) / 16000.0
        active_hotwords = select_relevant_hotwords(
            self._hotwords,
            prompt=prompt,
            audio_seconds=audio_seconds,
            recent_hotwords=self._recent_hotwords,
            max_words=self._hotwords_top_k,
            inline_threshold=self._hotwords_inline_threshold,
        )
        result = await self._recognize_once(prepared_pcm, prompt, active_hotwords)
        if active_hotwords and _is_suspect_with_hotwords(
            result.text,
            prompt=prompt,
            audio_seconds=result.audio_seconds,
        ):
            # 1.7B 对"热词+边界音频"偶发返空/纯回声/重复退化/严重吞字时，无热词重试一次挽回
            _logger.debug(
                "qwen hotwords output suspect (%r); retrying without hotwords",
                result.text[:40],
            )
            retry = await self._recognize_once(prepared_pcm, prompt, ())
            if retry.text and not _is_suspect_with_hotwords(
                retry.text,
                prompt=prompt,
                audio_seconds=retry.audio_seconds,
            ):
                result = retry
            elif not result.text:
                result = retry
        if result.text and self._hotwords:
            matched = extract_matched_hotwords(result.text, self._hotwords)
            if matched:
                self._recent_hotwords = matched
        return result

    async def _recognize_once(
        self, pcm: np.ndarray, prompt: str, hotwords: tuple[str, ...]
    ) -> OfflineRecognitionResult:
        started = time.monotonic()
        sample_count = int(np.asarray(pcm).size)
        audio_seconds = float(sample_count) / 16000.0
        request_timeout_seconds = self._request_timeout_ms / 1000.0
        url = f"{self._base_url}/v1/chat/completions"
        request_metadata = {
            "method": "POST",
            "url": url,
            "timeout_ms": self._request_timeout_ms,
            "audio_seconds": audio_seconds,
            "sample_count": sample_count,
        }
        payload = await asyncio.to_thread(build_chat_request, pcm, hotwords=hotwords)
        client = self._get_client()

        try:
            response = await client.post(
                url,
                json=payload,
                timeout=request_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise QwenRequestError(
                QwenRequestFailure(
                    category="transport",
                    error_type=type(exc).__name__,
                    message=str(exc),
                    **request_metadata,
                )
            ) from exc

        if not response.is_success:
            body, truncated = _bounded_response_body(response)
            raise QwenRequestError(
                QwenRequestFailure(
                    category="http_status",
                    error_type="HTTPStatusError",
                    message=f"Qwen request returned HTTP {response.status_code}",
                    status_code=response.status_code,
                    response_body=body,
                    response_body_truncated=truncated,
                    **request_metadata,
                )
            )

        try:
            raw_response = response.json()
        except ValueError as exc:
            body, truncated = _bounded_response_body(response)
            raise QwenRequestError(
                QwenRequestFailure(
                    category="invalid_json",
                    error_type=type(exc).__name__,
                    message=str(exc),
                    status_code=response.status_code,
                    response_body=body,
                    response_body_truncated=truncated,
                    **request_metadata,
                )
            ) from exc

        try:
            text = clean_qwen_text(raw_response)
        except Exception as exc:
            body, truncated = _bounded_response_body(response)
            raise QwenRequestError(
                QwenRequestFailure(
                    category="invalid_response",
                    error_type=type(exc).__name__,
                    message=str(exc),
                    status_code=response.status_code,
                    response_body=body,
                    response_body_truncated=truncated,
                    **request_metadata,
                )
            ) from exc

        if hotwords:
            # 剥掉热词提示语回声；若整段都是回声则留空，交由外层无热词重试挽回
            text = strip_hotwords_echo(text, fallback="")
        # 轻量文本后处理（去控制标记、汉字间异常空格、重复标点、统一繁转简）
        text = normalize_qwen_text(text)

        elapsed_ms = (time.monotonic() - started) * 1000.0
        rtf = elapsed_ms / (audio_seconds * 1000.0) if audio_seconds > 0 else 0.0
        return OfflineRecognitionResult(
            text=text,
            elapsed_ms=elapsed_ms,
            audio_seconds=audio_seconds,
            rtf=rtf,
            raw_response=raw_response,
            timings=parse_timings(raw_response),
        )

    async def close(self) -> None:
        if self._client is not None:
            client = self._client
            self._client = None
            await client.aclose()

    def set_hotwords(self, hotwords: tuple[str, ...]) -> None:
        """运行时热更新热词表，后续精修请求立即生效。"""
        self._hotwords = tuple(hotwords)
        self._recent_hotwords = ()
