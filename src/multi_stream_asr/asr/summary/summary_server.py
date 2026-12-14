from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import TextIO
from urllib.error import URLError
from urllib.request import urlopen

from multi_stream_asr.asr.summary.config import SummaryConfig
from multi_stream_asr.utils.process import run_best_effort

_logger = logging.getLogger(__name__)

SUMMARY_PID_PATH = Path("/tmp/multi-stream-asr/summary-llama-server.pid")
DEFAULT_SUMMARY_CORES = "10,11,12,13,14,15"
DEFAULT_SUMMARY_NICE = 15


def _resolve_summary_cores() -> tuple[str, int]:
    """读取纪要服务绑核列表（SUMMARY_CORES 覆盖），返回 (逗号分隔串, 核数)。"""
    raw = os.getenv("SUMMARY_CORES", "").strip()
    if not raw:
        raw = DEFAULT_SUMMARY_CORES
    parts = [tok.strip() for tok in raw.replace(";", ",").split(",") if tok.strip()]
    if not parts:
        parts = DEFAULT_SUMMARY_CORES.split(",")
    return ",".join(parts), len(parts)


def _resolve_summary_nice() -> int:
    raw = os.getenv("SUMMARY_NICE", "").strip()
    if not raw:
        return DEFAULT_SUMMARY_NICE
    try:
        return max(0, min(19, int(raw)))
    except ValueError:
        _logger.warning("SUMMARY_NICE 非法值 %r，回退默认 %d", raw, DEFAULT_SUMMARY_NICE)
        return DEFAULT_SUMMARY_NICE


def is_server_healthy(url: str, timeout: float) -> bool:
    try:
        with urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, ValueError, json.JSONDecodeError):
        return False
    return payload.get("status") == "ok"


class SummaryServerManager:
    """Lifecycle manager for the standalone llama-server used for summaries."""

    def __init__(
        self,
        config: SummaryConfig,
        *,
        health_timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 1.0,
        stop_timeout_seconds: float = 5.0,
    ) -> None:
        self._config = config
        self._health_timeout_seconds = health_timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._stop_timeout_seconds = stop_timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._log_handle: TextIO | None = None
        self._pid_path = SUMMARY_PID_PATH

    def _cleanup_stale_pid(self) -> None:
        if os.name != "posix":
            return
        try:
            pid = int(self._pid_path.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, OSError, ValueError):
            self._pid_path.unlink(missing_ok=True)
            return
        if pid <= 0:
            self._pid_path.unlink(missing_ok=True)
            return
        try:
            cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode(
                "utf-8", errors="replace"
            )
        except OSError:
            self._pid_path.unlink(missing_ok=True)
            return
        if (
            self._config.llama_server_bin in cmdline
            and f"--port\x00{self._config.port}" in cmdline
        ):
            _logger.warning("cleaning up stale summary llama-server pid=%d", pid)
            try:
                os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + self._stop_timeout_seconds
                while time.monotonic() < deadline and (Path("/proc") / str(pid)).exists():
                    time.sleep(0.05)
                if (Path("/proc") / str(pid)).exists():
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._pid_path.unlink(missing_ok=True)

    @property
    def base_url(self) -> str:
        return self._config.base_url_or_default

    @property
    def exit_code(self) -> int | None:
        return None if self._process is None else self._process.poll()

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("summary llama-server is already started")
        if not self._config.auto_start:
            raise RuntimeError("summary auto_start is disabled")
        if self._config.provider != "llama":
            raise RuntimeError(
                f"summary server can only be auto-started with provider=llama, got {self._config.provider}"
            )

        model_path = Path(self._config.model_path).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"summary model not found: {model_path}")

        self._cleanup_stale_pid()

        # Spacemit X100 性能核默认 10-15（可通过 SUMMARY_CORES 错开实时 Qwen 核）；
        # 同时通过 SUMMARY_NICE（默认 15 > QWEN_NICE 10）降调度优先级，
        # 避免纪要生成与多路实时 ASR 在同核竞争导致实时链路卡顿。
        performance_cores, core_count = _resolve_summary_cores()
        num_threads = min(max(self._config.num_threads, 1), core_count)
        nice_value = _resolve_summary_nice()

        command = [
            self._config.llama_server_bin,
            "-m",
            str(model_path),
            "--host",
            self._config.host,
            "--port",
            str(self._config.port),
            "-np",
            "1",
            "-c",
            str(self._config.ctx_size),
            "-t",
            str(num_threads),
            "-ngl",
            str(self._config.n_gpu_layers),
        ]

        log_dir = Path("output/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_handle = (log_dir / "summary-server.log").open(
            "w", encoding="utf-8"
        )
        env = os.environ.copy()
        env["SPACEMIT_PERFER_CORE_ID"] = performance_cores

        popen_kwargs: dict[str, object] = {
            "env": env,
            "stdout": self._log_handle,
            "stderr": self._log_handle,
            "text": True,
        }
        if os.name == "posix" and nice_value > 0:
            popen_kwargs["preexec_fn"] = lambda nv=nice_value: os.nice(nv)

        try:
            self._process = subprocess.Popen(command, **popen_kwargs)
            try:
                self._pid_path.parent.mkdir(parents=True, exist_ok=True)
                self._pid_path.write_text(f"{self._process.pid}\n", encoding="utf-8")
            except OSError:
                pass
            self._wait_for_health()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        process = self._process
        try:
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=self._stop_timeout_seconds)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                        process.wait(timeout=self._stop_timeout_seconds)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
            self._log_handle = None
            self._process = None
            self._pid_path.unlink(missing_ok=True)
            run_best_effort(["spacemit-tcm-smi", "-c"])

    def _wait_for_health(self) -> None:
        url = f"{self.base_url}/health"
        deadline = time.monotonic() + self._health_timeout_seconds
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    f"summary llama-server exited before health check: {self._process.poll()}"
                )
            if is_server_healthy(url, timeout=min(self._poll_interval_seconds, 2.0)):
                _logger.info("summary llama-server is healthy at %s", self.base_url)
                return
            time.sleep(self._poll_interval_seconds)
        raise RuntimeError(
            f"summary llama-server health timed out on port {self._config.port}"
        )
