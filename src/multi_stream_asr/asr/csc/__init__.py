"""MacBERT4CSC 纯文本纠错模块。"""

from multi_stream_asr.asr.csc.client import CscClient, CscCorrectResult
from multi_stream_asr.asr.csc.config import CscConfig

__all__ = ["CscClient", "CscConfig", "CscCorrectResult"]
