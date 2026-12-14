"""MacBERT4CSC 共享 ONNX 纠错服务。

独立进程运行，所有 lane 共用。只依赖 onnxruntime + 纯 Python tokenizer，
板卡上不需要 transformers/torch。
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from multi_stream_asr.asr.csc.config import CscConfig
from multi_stream_asr.asr.csc.tokenizer import BertWordPieceTokenizer

_logger = logging.getLogger(__name__)


class CscCorrector:
    def __init__(self, config: CscConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("onnxruntime is required for CSC service") from exc

        model_path = config.model_path
        vocab_path = config.vocab_path
        if not model_path.is_file():
            raise FileNotFoundError(f"CSC model not found: {model_path}")
        if not vocab_path.is_file():
            raise FileNotFoundError(f"CSC vocab not found: {vocab_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = config.num_threads
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = BertWordPieceTokenizer(vocab_path)
        self._max_chars = config.max_text_chars
        _logger.info("CSC model loaded: %s", model_path)

    def correct(self, text: str) -> tuple[str, float]:
        started = time.perf_counter()
        if not text or not text.strip():
            return text, 0.0
        input_ids = self._tokenizer.tokenize(text[: self._max_chars])
        length = len(input_ids)
        attention = [1] * length
        token_types = [0] * length
        array = np.asarray(
            [input_ids, attention, token_types], dtype=np.int64
        )
        logits = self._session.run(
            None,
            {
                "input_ids": array[0:1],
                "attention_mask": array[1:2],
                "token_type_ids": array[2:3],
            },
        )[0][0]
        predicted = np.argmax(logits, axis=-1).tolist()
        output = self._tokenizer.decode(predicted)
        elapsed = (time.perf_counter() - started) * 1000.0
        return output, elapsed


def _build_handler(corrector: CscCorrector) -> type[BaseHTTPRequestHandler]:
    class CscHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            _logger.debug("csc http: " + format, *args)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json({"status": "ok"})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/correct":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(size))
                text = payload.get("text")
                if not isinstance(text, str):
                    raise ValueError("text must be a string")
                corrected, elapsed = corrector.correct(text)
                self._send_json(
                    {
                        "text": corrected,
                        "changed": corrected != text,
                        "elapsed_ms": elapsed,
                    }
                )
            except Exception as exc:
                _logger.exception("CSC correction failed")
                self._send_json({"error": str(exc)}, status=500)

    return CscHandler


def serve(config: CscConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    corrector = CscCorrector(config)
    server = ThreadingHTTPServer(
        (config.host, config.port), _build_handler(corrector)
    )
    _logger.info("CSC service listening on %s:%d", config.host, config.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="csc-server")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--max-text-chars", type=int, default=160)
    args = parser.parse_args()
    config = CscConfig(
        model_dir=args.model_dir,
        host=args.host,
        port=args.port,
        num_threads=args.num_threads,
        max_text_chars=args.max_text_chars,
    )
    serve(config)


if __name__ == "__main__":
    main()
