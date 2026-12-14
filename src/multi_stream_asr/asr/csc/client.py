"""MacBERT4CSC 客户端 + 生命周期管理。"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from urllib.error import URLError
from urllib.request import urlopen

import httpx

from multi_stream_asr.asr.csc.config import CscConfig

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CscCorrectResult:
    text: str
    elapsed_ms: float
    changed: bool
    fallback: bool = False


class CscClient:
    def __init__(self, config: CscConfig) -> None:
        self._config = config
        self._url = f"{config.base_url}/correct"
        self._client = httpx.AsyncClient(timeout=config.timeout_ms / 1000.0)

    async def close(self) -> None:
        await self._client.aclose()

    async def correct(self, text: str) -> CscCorrectResult:
        fallback = CscCorrectResult(text=text, elapsed_ms=0.0, changed=False, fallback=True)
        if not text or not text.strip():
            return fallback
        if len(text) > self._config.max_text_chars:
            return fallback
        try:
            response = await self._client.post(
                self._url, json={"text": text}
            )
            response.raise_for_status()
            payload = response.json()
            corrected = payload.get("text")
            if not isinstance(corrected, str) or not corrected.strip():
                return fallback
            if len(corrected) != len(text):
                _logger.warning(
                    "CSC length mismatch (%d -> %d); fallback", len(text), len(corrected)
                )
                return fallback
            changed_chars = sum(a != b for a, b in zip(text, corrected))
            ratio = changed_chars / max(len(text), 1)
            if (
                changed_chars < self._config.min_change_chars
                or ratio > self._config.max_change_ratio
            ):
                if changed_chars and ratio > self._config.max_change_ratio:
                    _logger.warning(
                        "CSC change ratio %.2f exceeds %.2f; fallback",
                        ratio,
                        self._config.max_change_ratio,
                    )
                return fallback
            return CscCorrectResult(
                text=corrected,
                elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
                changed=changed_chars > 0,
            )
        except Exception as exc:
            _logger.warning("CSC request failed (%s); fallback", exc)
            return fallback


def csc_healthy(config: CscConfig, timeout: float = 1.0) -> bool:
    try:
        with urlopen(f"{config.base_url}/health", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("status") == "ok"
    except (OSError, URLError, ValueError, json.JSONDecodeError):
        return False


class CscServerManager:
    """CSC 服务进程生命周期管理。"""

    def __init__(self, config: CscConfig) -> None:
        self._config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._log_handle: TextIO | None = None

    @property
    def exit_code(self) -> int | None:
        return None if self._process is None else self._process.poll()

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, *, health_timeout_seconds: float = 120.0) -> None:
        if self._process is not None:
            raise RuntimeError("CSC server is already started")
        if not self._config.auto_start:
            raise RuntimeError("CSC auto_start is disabled")
        if not self._config.model_path.is_file():
            raise FileNotFoundError(f"CSC model not found: {self._config.model_path}")
        if not self._config.vocab_path.is_file():
            raise FileNotFoundError(f"CSC vocab not found: {self._config.vocab_path}")
        if csc_healthy(self._config, timeout=0.2):
            _logger.info("CSC service already running at %s", self._config.base_url)
            return

        log_dir = Path("output/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_handle = (log_dir / "csc-server.log").open("wb")
        command = [
            sys.executable,
            "-m",
            "multi_stream_asr.asr.csc.server",
            "--model-dir",
            str(self._config.model_dir),
            "--host",
            self._config.host,
            "--port",
            str(self._config.port),
            "--num-threads",
            str(self._config.num_threads),
            "--max-text-chars",
            str(self._config.max_text_chars),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdout=self._log_handle,
                stderr=self._log_handle,
                start_new_session=True,
            )
            deadline = time.monotonic() + health_timeout_seconds
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"CSC server exited before health check: {self._process.returncode}"
                    )
                if csc_healthy(self._config, timeout=1.0):
                    _logger.info("CSC service healthy at %s", self._config.base_url)
                    return
                time.sleep(0.5)
            raise RuntimeError("CSC service health check timed out")
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        self._process = None
