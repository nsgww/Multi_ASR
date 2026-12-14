# 实时转写链路：Paraformer + Silero VAD + MacBERT4CSC

## 链路

```text
音频 → Paraformer(sherpa-onnx streaming, 每 lane 独立) → Silero VAD 断句
     → raw final 文本 → MacBERT4CSC ONNX 文本纠错 → FINAL
     → 敏感词过滤 / 声纹 / KWS / 摘要 / WebSocket / 落盘
```

只替换了"实时转写 + 校正"这条链路。声纹、KWS、摘要、敏感词、文件转写、Web/组播/本地麦全部保留。

## Role 映射（全部走 `current-roles.json`，不硬编码路径）

| Role | 用途 | 模型目录内容 |
|---|---|---|
| `streaming-asr` | Paraformer 实时转写 | `tokens.txt` + `encoder*.onnx` + `decoder*.onnx`（优先 int8） |
| `vad` | Silero VAD 断句 | `silero_vad.onnx` / `model.onnx` / `vad.onnx` |
| `text-correction` | MacBERT4CSC 纠错 | `model.onnx` + `vocab.txt` |

存在 `text-correction` role 时，CSC 自动启用；没有该 role 时 CSC 关闭，文本直通。

## MacBERT4CSC 模型

本机开发模型：`E:\model\macbert4csc-base-chinese`（ONNX 474MB，vocab.txt）。
ONNX 输入：`input_ids` / `attention_mask` / `token_type_ids`（int64 `[batch, seq]`）；输出：`logits [batch, seq, 21128]`。
逐位置取 `argmax` 即为纠错结果；实测 `散歩→散步`、`它们→他们`。

Tokenizer 为纯 Python 实现（`src/multi_stream_asr/asr/csc/tokenizer.py`），只读 `vocab.txt`，板卡上不需要 transformers/torch。

## 服务

共享服务 `multi_stream_asr.asr.csc.server`，所有 lane 共用一份模型：

- `GET /health` → `{"status":"ok"}`
- `POST /correct` → `{"text": "..."}` → `{"text": "...", "changed": bool, "elapsed_ms": float}`

由 `ProcessPipelineManager.load_models()` 启动、`unload_models()` 停止。日志在 `output/logs/csc-server.log`。
启动失败默认只告警并禁用 CSC，不阻断转写；`CscConfig.strict_start=True` 时改为阻断。

## 回退护栏

以下情况直接返回 Paraformer 原文，不产生错误事件：

- 服务不可达 / 超时（默认 500ms）
- 输出与输入长度不一致
- 改字比例超过 `max_change_ratio`（默认 0.35）

回退时在 `model_outputs` 记录 `model=macbert4csc, status=fallback`；成功时 `status=final`。

## 环境变量 / 配置

`CscConfig` 字段：`enabled` / `auto_start` / `host` / `port` / `model_dir` / `timeout_ms` /
`max_text_chars` / `max_change_ratio` / `num_threads` / `strict_start`。

VAD 参数由 `VadConfig` 提供（替代旧环境变量）：`threshold` / `loud_trigger` / `min_silence` /
`min_speech` / `pre_buffer` / `max_utt`。仍可用 `VAD_MODEL_DIR` 指定模型目录。
