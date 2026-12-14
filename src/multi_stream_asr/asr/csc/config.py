from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_CSC_MODEL_DIR = Path("/var/lib/models/speech/csc/macbert4csc-base-chinese")


@dataclass(frozen=True)
class CscConfig:
    """MacBERT4CSC 共享 ONNX 服务配置。

    ``enabled=False`` 时链路完全不调用 CSC，文本直通，行为与未引入该模块一致。
    """

    enabled: bool = False
    auto_start: bool = True
    host: str = "127.0.0.1"
    port: int = 8091
    model_dir: Path = DEFAULT_CSC_MODEL_DIR
    model_filename: str = "model.onnx"
    vocab_filename: str = "vocab.txt"
    timeout_ms: int = 3000
    max_text_chars: int = 512
    max_change_ratio: float = 0.5
    min_change_chars: int = 1
    num_threads: int = 2
    strict_start: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.timeout_ms <= 60000:
            raise ValueError("timeout_ms must be within (0, 60000]")
        if self.max_text_chars < 1:
            raise ValueError("max_text_chars must be >= 1")
        if not 0.0 <= self.max_change_ratio <= 1.0:
            raise ValueError("max_change_ratio must be within [0, 1]")
        if self.num_threads < 1:
            raise ValueError("num_threads must be >= 1")

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_filename

    @property
    def vocab_path(self) -> Path:
        return self.model_dir / self.vocab_filename
