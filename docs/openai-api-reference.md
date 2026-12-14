# Multi-Stream ASR 接口说明文档（OpenAI 风格）

本文档参照 OpenAI API Reference 的组织方式，说明 `multi-stream-asr` 对外提供的 HTTP REST 与 WebSocket 实时转写接口、请求参数及返回字段。

> **说明**：本文档以当前代码库（`src/multi_stream_asr/web/server.py`）的**实际实现**为准。与 OpenAI 官方 API 不完全一致的地方（如离线转写的 NDJSON 流式响应、WebSocket 事件结构、错误体格式），均在对应章节及[附录 A](#附录-a与-openai-官方-api-的差异对照)中明确标出。

---

## 目录

- [1. 基础约定](#1-基础约定)
- [2. 错误码与错误格式](#2-错误码与错误格式)
- [3. 接口总览](#3-接口总览)
- [4. 音频转写（Audio）](#4-音频转写audio)
- [5. 实时转写（Realtime / WebSocket）](#5-实时转写realtime--websocket)
- [6. 组播任务管理（Multicast）](#6-组播任务管理multicast)
- [7. 历史转写与纪要（Transcripts & Summaries）](#7-历史转写与纪要transcripts--summaries)
- [8. 声纹库管理（Speakers）](#8-声纹库管理speakers)
- [9. 词表与唤醒配置（Configuration）](#9-词表与唤醒配置configuration)
- [10. 模型与服务状态（Models & Service）](#10-模型与服务状态models--service)
- [附录 A：与 OpenAI 官方 API 的差异对照](#附录-a与-openai-官方-api-的差异对照)

---

## 1. 基础约定

| 项目 | 约定 |
|------|------|
| **Base URL** | `http://<板子IP>:8000`（默认部署端口为 `8000`；可通过启动参数 `--port` 修改） |
| **路径前缀** | 业务资源接口统一使用 `/v1/*`；模型池与运维接口使用 `/api/*` |
| **请求编码** | JSON 接口为 `application/json; charset=utf-8`；文件上传为 `multipart/form-data` |
| **响应编码** | `application/json; charset=utf-8`（文件下载、纯文本流及 NDJSON 流除外） |
| **身份鉴权** | 当前版本默认**不校验 API Key**（面向板端/内网直连）。若部署在鉴权网关之后，可按 OpenAI 约定携带请求头 `Authorization: Bearer <API_KEY>` |
| **时间戳** | `timestamp_ms`、`ts` 为 Unix 毫秒时间戳（整数）；`mtime` 为 Unix 秒时间戳（整数）；`mtime_iso` 为本地时间 ISO-8601 字符串 |
| **CORS** | 服务端默认允许所有来源（`allow_origins=["*"]`）跨域访问 |

---

## 2. 错误码与错误格式

### 2.1 当前服务实际错误格式

除特别说明外，接口出错时返回如下结构（FastAPI 默认格式）：

```json
{
  "detail": "错误描述信息"
}
```

当请求体字段类型/缺失校验失败（HTTP `422`）时，`detail` 为错误对象数组：

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "group"],
      "msg": "Field required",
      "input": {}
    }
  ]
}
```

> **特例**：`POST /v1/transcripts/{filename}/summary` 在纪要功能未启用时返回 HTTP `503`，响应体为 `{"provider": "disabled", "reason": "summary disabled"}`，不包含 `detail` 字段。

若前端需要按 OpenAI 的 `error.message` 结构统一处理，可在客户端做一层兼容适配（映射关系见[附录 A](#附录-a与-openai-官方-api-的差异对照)）。

### 2.2 常见 HTTP 状态码

| 状态码 | 含义 | 典型场景 |
|--------|------|----------|
| `200` | 成功 | 请求正常完成（WebSocket 建连成功为 `101 Switching Protocols`） |
| `400` | 请求参数非法 | 组播地址不在 `224.0.0.0/4`、词表超长/含非法 token、分页参数越界 |
| `404` | 资源不存在 | 组播任务不存在、转写文件或纪要不存在、声纹不存在 |
| `409` | 状态冲突 | 未卸载模型就修改通道数/模型、存在活跃会话时卸载模型 |
| `422` | 语义/格式校验失败 | 上传非法 WAV 文件、不支持的采样位宽、模型配置非法 |
| `500` | 服务端内部错误 | 声纹设备枚举失败、纪要生成推理失败、纪要文件损坏 |
| `503` | 服务未就绪 | 模型未加载（`service is not loaded`）、声纹/纪要功能未启用 |

---

## 3. 接口总览

| 分类 | 方法 / 协议 | 路径 | 说明 |
|------|------------|------|------|
| 音频转写 | `POST` | `/v1/audio/transcriptions` | 上传 WAV 文件离线转写（流式返回） |
| 音频设备 | `GET` | `/v1/audio/devices` | 列出板端可用音频输入设备 |
| 实时转写 | `WS` | `/ws/stream` | 浏览器/WebUI 麦克风推流实时转写 |
| 实时转写 | `WS` | `/ws/multicast` | 收听指定 UDP 组播的实时转写结果 |
| 实时转写 | `WS` | `/ws/local_mic` | 开发板本机麦克风实时转写 |
| 组播管理 | `GET` | `/v1/multicast` | 查询当前组播转写任务列表 |
| 组播管理 | `POST` | `/v1/multicast/start` | 开启一路组播转写任务 |
| 组播管理 | `POST` | `/v1/multicast/stop` | 停止并释放一路组播转写任务 |
| 组播管理 | `POST` | `/v1/multicast/modify` | 修改已有组播任务的地址 |
| 历史转写 | `GET` | `/v1/transcripts` | 分页查询历史转写列表 |
| 历史转写 | `GET` | `/v1/transcripts/{filename}` | 获取转写全文（纯文本或 JSON） |
| 会议纪要 | `GET` | `/v1/transcripts/{filename}/summary` | 读取已生成的会议纪要 |
| 会议纪要 | `POST` | `/v1/transcripts/{filename}/summary` | 生成或重新生成会议纪要 |
| 声纹库 | `GET` | `/v1/speakers` | 查询已注册声纹列表 |
| 声纹库 | `POST` | `/v1/speakers` | 上传音频注册声纹 |
| 声纹库 | `DELETE` | `/v1/speakers/{name}` | 删除指定人员声纹 |
| 词表配置 | `GET` / `PUT` | `/v1/config/words` | 查询 / 更新热词、敏感词、唤醒词 |
| 词表配置 | `POST` | `/v1/config/words/upload` | 上传文件整体替换词表 |
| 唤醒配置 | `GET` / `PUT` | `/v1/config/wakeup` | 查询 / 更新唤醒后限时转写窗口 |
| 服务状态 | `GET` | `/health` | 查询模型池、会话与唤醒模块状态 |
| 模型管理 | `POST` | `/api/models/validate` | 校验离线模型目录与必需文件 |
| 模型管理 | `POST` | `/api/models/load` | 加载模型（支持通道数热重建） |
| 模型管理 | `POST` | `/api/models/unload` | 卸载模型 |
| 模型管理 | `POST` | `/reload` | OpenStore 换模回调（重启服务生效） |
| 服务信息 | `GET` | `/` | 获取服务元信息（返回 JSON，非 HTML 页面） |

---

## 4. 音频转写（Audio）

### `POST /v1/audio/transcriptions`

上传音频文件进行离线转写。对应 OpenAI 的 Audio Transcriptions 接口，内部按固定 **5 秒窗口**切片并使用 SenseVoice 识别，自动过滤敏感词并将全文落盘。

> **前置条件**：模型池必须处于 `loaded` 状态，否则返回 `503 {"detail": "service is not loaded"}`。

**请求体（`multipart/form-data`）**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `file` | file | 是 | - | WAV 音频文件。支持 16/32-bit PCM；多声道自动混为单声道；非 16 kHz 自动重采样至 16 kHz |
| `response_format` | string | 否 | `"json"` | 返回格式：`"json"` 返回 **NDJSON 流**（`application/x-ndjson`）；`"text"` 返回纯文本流（`text/plain`，每行一段非空文本） |
| `enable_summary` | boolean | 否 | `false` | 转写完成后是否生成会议纪要（需服务端启用离线纪要） |

**响应：`response_format = "text"`**

`Content-Type: text/plain`，流式输出非空分段文本，每行一段：

```text
第一段识别文本
第二段识别文本
```

**响应：`response_format = "json"`（默认，NDJSON 流）**

`Content-Type: application/x-ndjson`。每行是一个独立的 JSON 对象，按以下顺序下发：

1. **首行：切片状态（`type = "status"`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 固定为 `"status"` |
| `status` | string | 固定为 `"segmented"`，表示音频切片完成 |
| `pcm_samples` | integer | 重采样后的 PCM 总采样点数（16 kHz） |
| `duration_s` | number | 音频总时长（秒） |
| `chunk_seconds` | number | 固定切片窗口秒数，默认 `5.0` |
| `segment_count` | integer | 切片总数 |

```json
{"type": "status", "status": "segmented", "pcm_samples": 160000, "duration_s": 10.0, "chunk_seconds": 5.0, "segment_count": 2}
```

2. **中间行：分段转写结果（`type = "transcript"`，每个切片一行）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 固定为 `"transcript"` |
| `is_final` | boolean | 固定为 `true` |
| `is_partial` | boolean | 固定为 `false` |
| `index` | integer | 分段序号，从 `0` 开始 |
| `start_s` | number | 分段起始时间（秒） |
| `end_s` | number | 分段结束时间（秒） |
| `samples` | integer | 该分段的采样点数 |
| `segment` | object | 分段内容对象 |
| `segment.text` | string | 分段识别文本（已做敏感词过滤，可能为空字符串） |
| `segment.start_time` | number | 分段起始时间（秒），同 `start_s` |
| `segment.end_time` | number | 分段结束时间（秒），同 `end_s` |

```json
{"type": "transcript", "is_final": true, "is_partial": false, "index": 0, "start_s": 0.0, "end_s": 5.0, "samples": 80000, "segment": {"text": "我们今天讨论一下进度。", "start_time": 0.0, "end_time": 5.0}}
```

3. **末行：转写汇总（`type = "finish"`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 固定为 `"finish"` |
| `text` | string | 所有非空分段以空格拼接后的完整转写文本 |
| `segment_count` | integer | 总切片数 |
| `non_empty_segments` | integer | 识别出非空文本的分段数 |
| `chunk_seconds` | number | 切片窗口秒数（`5.0`） |
| `transcript_file` | object | 落盘文件信息 |
| `transcript_file.filename` | string | 文件名，格式为 `offline-lane0-YYYYMMDD-HHMM.txt` |
| `transcript_file.download_url` | string | 全文下载路径，如 `/v1/transcripts/offline-lane0-20261214-1000.txt` |
| `summary` | object | 纪要结果对象（未请求或失败时见下方 `summary` 结构说明） |
| `error` | object | 可选。仅当无有效语音（`"empty transcript: no speech recognized"`）或识别异常时返回，含 `message` 字段 |

```json
{
  "type": "finish",
  "text": "我们今天讨论一下进度。",
  "segment_count": 2,
  "non_empty_segments": 1,
  "chunk_seconds": 5.0,
  "transcript_file": {
    "filename": "offline-lane0-20261214-1000.txt",
    "download_url": "/v1/transcripts/offline-lane0-20261214-1000.txt"
  },
  "summary": {
    "provider": "disabled",
    "reason": "not requested"
  }
}
```

> 若流式识别中途发生异常，会输出一行 `{"error": {"message": "<异常类型>: <描述>"}}` 后结束流。

**错误响应**

- `503`：`{"detail": "service is not loaded"}`
- `422`：`{"detail": "invalid WAV file: ..."}` 或 `{"detail": "unsupported sample width"}`

---

### `GET /v1/audio/devices`

列出开发板上可用的 PyAudio 音频输入设备（供 `/ws/local_mic` 的 `device` 参数使用）。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `devices` | array | 输入设备列表（仅包含 `maxInputChannels > 0` 的设备） |
| `devices[].index` | integer | 设备索引，可作为 `/ws/local_mic?device=` 参数 |
| `devices[].name` | string | 设备名称 |
| `devices[].max_input_channels` | integer | 最大输入声道数 |
| `devices[].default_sample_rate` | integer | 设备默认采样率（Hz） |

```json
{
  "devices": [
    {
      "index": 0,
      "name": "USB Audio Device",
      "max_input_channels": 1,
      "default_sample_rate": 16000
    }
  ]
}
```

**错误响应**：`500`（`pyaudio` 不可用或设备枚举失败）。

---

## 5. 实时转写（Realtime / WebSocket）

实时转写采用 WebSocket 长连接，文本帧为 **JSON 控制/事件消息**，二进制帧为 **PCM16 音频数据**。协议组织方式参照 OpenAI Realtime API，分为「客户端事件」与「服务端事件」。

> **重要提示（旧版 `/ws` 已废弃）**：
> 仓库遗留的旧页面 `src/multi_stream_asr/web/static/index.html` 中连接的 `ws://<板子IP>:8000/ws` **在当前后端已不存在**，且 `GET /` 不再托管该 HTML 页面。WebUI（浏览器麦克风）请统一使用 **`/ws/stream`**。

### 5.1 连接端点与查询参数

| 端点 | 音频来源 | 是否需要客户端推音频 | 连接断开行为 |
|------|----------|----------------------|--------------|
| `/ws/stream` | 浏览器 / WebUI 客户端麦克风 | 是（Binary PCM16 帧） | 自动收尾并释放 lane 会话 |
| `/ws/multicast` | 服务端加入 UDP 组播收流 | 否 | 仅断开收听（listener），**后台组播任务继续运行**，重连可补发定稿 |
| `/ws/local_mic` | 开发板本机麦克风 | 否 | 停止采集、自动收尾并释放 lane 会话 |

**1) `/ws/stream` 查询参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `sample_rate` | integer | `16000` | 推送 PCM 的采样率（Hz），需与客户端实际采集一致 |
| `wakeup` | boolean | `true` | 是否启用唤醒词门控。纯实时转写建议设为 `false`（`start` 后立即出字） |

**2) `/ws/multicast` 查询参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `group` | string | `224.2.1.168` | IPv4 组播地址（`224.0.0.0/4`） |
| `port` | integer | `6020` | 组播 UDP 端口 |
| `local_ip` | string | `"0.0.0.0"` | 加入组播的本机网卡 IP（多网卡时指定） |
| `packet_bytes` | integer | `1280` | 每个 UDP 包字节数 |
| `use_full_packet` | boolean | `false` | 是否整包均为有效 PCM（`false` 按 sm-sdk 包格式解析前 640 字节） |
| `heartbeat_interval` | number | `5.0` | CMD_B 硬件组播源唤醒心跳间隔（秒），`0` 关闭 |
| `wakeup` | boolean | `true` | 是否启用唤醒词门控 |

**3) `/ws/local_mic` 查询参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `device` | integer \| string | 自动扫描 | 输入设备索引或名称；缺省时自动选用第一个可用输入设备 |
| `sample_rate` | integer | `16000` | 采集采样率（Hz） |
| `chunk` | integer | `512` | 每次采集的帧数（samples） |
| `wakeup` | boolean | `true` | 是否启用唤醒词门控 |

**音频格式要求（推流链路 `/ws/stream`）**

- 编码：PCM 有符号 16-bit little-endian（PCM16）
- 声道：单声道（mono，`channels = 1`）
- 采样位宽：2 字节（`width = 2`）
- 建议每包 20~100 ms 音频（16 kHz 下 100 ms = 3200 字节），收到 `status: "started"` 后再开始发送二进制帧。

**标准交互时序（`/ws/stream`）**

```text
客户端                                服务端
  | -------- WS Connect -------------> |
  | <----- status: ready ------------- |  (可以发送 config / start)
  | ---- config (可选，仅一次) -------> |
  | <----- config_ok ----------------- |
  | ---- {"type": "start"} -----------> |  (分配 lane)
  | <----- status: started (lane_id) - |
  | ==== Binary PCM16 音频帧 ========> |
  | <----- transcript (partial/final)- |  (持续下发识别结果)
  | <----- heartbeat (空闲每 15s) ---- |
  | ---- {"type": "finish"} ---------> |
  | <----- status: finalizing -------- |
  | <----- transcript (final 收尾) --- |
  | <----- saved (转写落盘路径) ------ |
  | <----- summary (若开启纪要) ------ |
  | <----- status: ready_for_new_transcription |
```

---

### 5.2 客户端事件（Client → Server）

所有控制消息均为 JSON 文本帧，通过 `type` 字段区分：

| `type` | 适用端点 | 参数 | 说明 |
|--------|----------|------|------|
| `config` | 全部 | `sample_rate` (int)、`channels` (int，须为 1)、`width` (int，须为 2) | 声明音频格式（可选，整次连接最多一次）；`sample_rate` 必须与 URL 参数一致 |
| `start` | 全部 | 无 | 开始转写。`/ws/multicast` 若任务未创建则自动创建，若已在运行则直接挂载收听 |
| `pause` | 全部 | 无 | 暂停识别（`/ws/stream` 暂停期间收到的音频帧被忽略） |
| `resume` | 全部 | 无 | 恢复识别 |
| `finish` / `done` | 全部 | `enable_summary` (bool，默认 `false`) | 结束当前转写，等待最终定稿、落盘并释放资源 |
| `new_transcription` | `/ws/stream`、`/ws/local_mic` | 无 | 结束上一轮并清空缓冲，创建新会话等待再次 `start` |
| `set_multicast_group` | `/ws/multicast` | `group` (string) | 切换收听的组播地址（**必须先 `finish` 停止当前任务**） |
| `regenerate_summary` | `/ws/local_mic` | 无 | 基于当前已落盘的转写全文强制重新生成纪要 |

**音频帧（Binary）**：直接发送 PCM16 原始字节（WebSocket Binary Frame），不要封装成 JSON。

---

### 5.3 服务端事件（Server → Client）

服务端下发的所有 JSON 消息均包含 `type` 字段。核心转写结果通过 `transcript` 事件推送。

#### 1) `transcript` — 实时转写结果（核心事件）

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 固定为 `"transcript"` |
| `lane_id` | integer | 处理该路音频的通道 ID（从 `0` 开始） |
| `sentence_id` | integer | 句子序号（按 VAD 断句递增） |
| `revision` | integer | 当前句子的修订版本号（同一句内单调递增；`sentence_id + revision` 唯一标识一个版本） |
| `is_partial` | boolean | `true` 表示中间结果（在线识别，会被后续更高 `revision` 覆盖）；`false` 表示定稿或暂存结果 |
| `is_final` | boolean | `true` 表示最终定稿（离线精修/纠错后结果，落盘以此为准） |
| `segment` | object | 句段内容 |
| `segment.text` | string | 识别文本（已做热词替换与敏感词过滤） |
| `segment.speaker` | object | 可选。仅当服务端启用声纹识别时存在 |
| `segment.speaker.id` | string | 会话内稳定的说话人机器标识，如 `"spk_1"` |
| `segment.speaker.label` | string | 展示用短标签，如 `"S1"`、`"S2"` |
| `segment.speaker.name` | string \| null | 声纹库命中时的真实姓名（如 `"张三"`）；未命中为 `null` |
| `segment.speaker.confidence` | number | 与声纹簇质心的余弦相似度（0~1，保留 4 位小数） |
| `segment.speaker.is_provisional` | boolean | `true` 表示尚未经过会话末二遍全局重聚类校准 |
| `timestamp_ms` | integer | 该结果产生时的 Unix 毫秒时间戳 |

```json
{
  "type": "transcript",
  "lane_id": 0,
  "sentence_id": 3,
  "revision": 2,
  "is_partial": false,
  "is_final": true,
  "segment": {
    "text": "我们今天讨论一下进度。",
    "speaker": {
      "id": "spk_1",
      "label": "S1",
      "name": "张三",
      "confidence": 0.8231,
      "is_provisional": false
    }
  },
  "timestamp_ms": 1763361000123
}
```

#### 2) `status` — 会话状态变更

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 固定为 `"status"` |
| `status` | string | 状态值：`ready`、`started`、`paused`、`resumed`、`finalizing`、`ready_for_new_transcription`、`wakeup`、`sleep` |
| `lane_id` | integer | 可选。分配通道后携带（`ready` 在 `/ws/stream` 首次连接时无此字段） |
| `message` | string | 可选。状态补充说明 |
| `keyword` | string | 可选。仅 `status = "wakeup"` 时存在，表示命中的唤醒词 |

**`status` 取值说明**

| 状态值 | 触发时机 |
|--------|----------|
| `ready` | 连接建立或 `new_transcription` 完成，等待 `start` |
| `started` | 识别会话已启动（携带真实 `lane_id`），可推流/收听 |
| `paused` / `resumed` | 暂停 / 恢复成功 |
| `finalizing` | 收到 `finish`，正在等待积压音频收尾定稿 |
| `ready_for_new_transcription` | 本轮收尾、落盘完成，lane 已释放，可开始新一轮 |
| `wakeup` | 唤醒词门控命中，开始进入限时转写窗口（附带 `keyword`） |
| `sleep` | 唤醒限时窗口到期，回到待唤醒状态（后续非收尾句被抑制） |

```json
{"type": "status", "status": "started", "lane_id": 0}
```

```json
{"type": "status", "status": "wakeup", "message": "现在开始接收数据转写", "keyword": "小开", "lane_id": 0}
```

#### 3) 其他服务端事件一览

| `type` | 字段 | 说明与示例 |
|--------|------|------------|
| `config_ok` | `lane_id` (int) | 音频格式确认成功；`start` 前分配前 `lane_id` 为 `-1`。`{"type": "config_ok", "lane_id": -1}` |
| `multicast_ok` | `group` (string)、`port` (int)、`lane_id` (int) | 组播参数设置成功（如 `set_multicast_group` 后），未启动时 `lane_id = -1` |
| `speaker_remap` | `lane_id` (int)、`mapping` (object) | 会话末说话人二遍重聚类标签映射（`旧标签 -> 新标签`）。**前端必须按整张表原子替换**，不可链式逐条替换。`{"type": "speaker_remap", "lane_id": 0, "mapping": {"S1": "S2", "S2": "S1"}}` |
| `kws` | `keyword` (string) | 唤醒词命中提示（在 `wakeup=true` 且门控首次激活时随 `status: wakeup` 一起下发）。`{"type": "kws", "keyword": "小开"}` |
| `saved` | `lane_id` (int)、`path` (string) | 转写全文已写入磁盘，`path` 为服务器本地绝对路径。`{"type": "saved", "lane_id": 0, "path": "/opt/multi-stream-asr/output/transcripts/stream-lane0-20261214-1000.txt"}` |
| `summary` | `summary` (string)、`text` (string)、`provider` (string)、`reason` (string)、`error` (string)、`regenerated` (bool)、`chunk_count` (int)、`lane_id` (int) | 纪要生成结果（仅 `finish` 携带 `enable_summary: true` 或调用 `regenerate_summary` 时下发；`provider` 为 `disabled`/`skipped`/`error` 时表示未生成及原因） |
| `finished` | `lane_id` (int) | lane 进程上报识别结束（`lane_finished`）时下发。`{"type": "finished", "lane_id": 0}` |
| `heartbeat` | `ts` (int) | 应用层空闲心跳。无业务消息时每 15 秒下发一次（可通过环境变量 `WS_HEARTBEAT_INTERVAL_SECONDS` 调整，`<=0` 关闭）。前端应将其用于看门狗保活判断，不作为业务事件展示。`{"type": "heartbeat", "ts": 1763361000123}` |
| `error` | `message` (string)、`lane_id` (int，可选) | 错误事件（参数非法、未知消息类型、识别超时或 lane 异常等）。`{"type": "error", "message": "unknown message type: foo"}` |

---

## 6. 组播任务管理（Multicast）

组播任务由服务端独立持有（不依赖 WebSocket 连接），开启后自动分配 lane 并将地址持久化到 `output/multicast_jobs.json`，服务重启后自动恢复。需要查看实时结果时，再用 WebSocket 连接 `/ws/multicast` 挂载收听。

### `GET /v1/multicast`

查询当前所有组播转写任务。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `jobs` | array | 组播任务列表（按 `group:port` 排序） |
| `jobs[].group` | string | 组播 IP 地址 |
| `jobs[].port` | integer | 组播端口 |
| `jobs[].lane_id` | integer | 占用的转写通道 ID |
| `jobs[].listeners` | integer | 当前挂载的 WebSocket 收听者数量 |
| `jobs[].finished` | boolean | 任务是否已结束 |
| `jobs[].packets_received` | integer | 已接收 UDP 包数（为 `0` 通常表示音源未推流） |
| `jobs[].frames_emitted` | integer | 已向 ASR 管道输出的音频帧数 |
| `jobs[].heartbeats_sent` | integer | 已发送的 CMD_B 唤醒心跳数 |
| `jobs[].transcript_sentences` | integer | 已累计的定稿句子数 |
| `max_jobs` | integer | 最大并发组播任务数（默认 `8`） |

```json
{
  "jobs": [
    {
      "group": "224.2.1.168",
      "port": 6020,
      "lane_id": 0,
      "listeners": 1,
      "finished": false,
      "packets_received": 51000,
      "frames_emitted": 10623,
      "heartbeats_sent": 30,
      "transcript_sentences": 12
    }
  ],
  "max_jobs": 8
}
```

### `POST /v1/multicast/start`

开启一路组播转写任务。同一 `group:port` 重复调用幂等复用已有任务。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `group` | string | 是 | - | IPv4 组播地址，必须在 `224.0.0.0/4` 范围内 |
| `port` | integer | 否 | `6020` | 组播端口（`1~65535`） |
| `local_ip` | string | 否 | `"0.0.0.0"` | 加入组播的本机网卡 IP |
| `packet_bytes` | integer | 否 | `1280` | 每个 UDP 包字节数 |
| `use_full_packet` | boolean | 否 | `false` | 是否整包均为有效 PCM |
| `heartbeat_interval` | number | 否 | `5.0` | CMD_B 心跳间隔秒数，`0` 关闭 |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | boolean | 固定为 `true` |
| `group` | string | 组播地址 |
| `port` | integer | 组播端口 |
| `lane_id` | integer | 分配的通道 ID |
| `note` | string | 收听提示信息 |

```json
{
  "ok": true,
  "group": "224.2.1.168",
  "port": 6020,
  "lane_id": 0,
  "note": "收听转写结果：WS 连 /ws/multicast?group=...&port=..."
}
```

**错误响应**：`400`（地址/端口非法，或任务数已达上限）。

### `POST /v1/multicast/stop`

停止指定组播任务、释放 lane 并从持久化清单中移除，同时按任务全文落盘。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `group` | string | 是 | - | 组播 IP 地址 |
| `port` | integer | 否 | `6020` | 组播端口 |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | boolean | 固定为 `true` |
| `group` | string | 组播地址 |
| `port` | integer | 组播端口 |
| `sentences` | integer | 本次任务累计的定稿句子数 |
| `transcript` | string | 可选。落盘转写文件的绝对路径（无内容落盘时省略） |

```json
{
  "ok": true,
  "group": "224.2.1.168",
  "port": 6020,
  "sentences": 12,
  "transcript": "/opt/multi-stream-asr/output/transcripts/multicast-lane0-20261214-1000.txt"
}
```

**错误响应**：`404`（`组播任务不存在: <group>:<port>`）。

### `POST /v1/multicast/modify`

修改已有组播任务的地址：沿用旧任务的接收参数，停止旧任务并启动新任务。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `old_group` | string | 是 | - | 原组播 IP 地址 |
| `old_port` | integer | 否 | `6020` | 原组播端口 |
| `new_group` | string | 是 | - | 新组播 IP 地址 |
| `new_port` | integer \| null | 否 | `null` | 新组播端口；缺省或 `null` 时沿用旧端口 |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | boolean | 固定为 `true` |
| `old_group` / `old_port` | string / int | 原组播地址与端口 |
| `group` / `port` | string / int | 新组播地址与端口 |
| `lane_id` | integer | 新任务占用的通道 ID |
| `note` | string | 提示原收听连接已断开，需用新地址重新收听 |

```json
{
  "ok": true,
  "old_group": "224.2.1.168",
  "old_port": 6020,
  "group": "224.2.1.169",
  "port": 6020,
  "lane_id": 0,
  "note": "原收听连接已断开，请用新地址重新收听"
}
```

**错误响应**：`400`（新地址非法或路数已满）；`404`（原任务不存在）。

---

## 7. 历史转写与纪要（Transcripts & Summaries）

### `GET /v1/transcripts`

按修改时间倒序分页查询历史转写记录。

**查询参数（Query）**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `limit` | integer | 否 | `50` | 每页条数，范围 `[1, 200]` |
| `offset` | integer | 否 | `0` | 偏移量，`>= 0` |
| `q` | string | 否 | `null` | 关键字过滤（不区分大小写，匹配文件名、正文预览或纪要预览） |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `total` | integer | 符合过滤条件的记录总数 |
| `limit` / `offset` | integer | 当前分页参数 |
| `meetings` | array | 当前页转写记录列表 |
| `meetings[].id` | string | 记录 ID（不含扩展名的文件名） |
| `meetings[].filename` | string | 转写文件名（如 `stream-lane0-20261214-1000.txt`） |
| `meetings[].title` | string | 标题（同 `id`） |
| `meetings[].source` | string | 来源：`stream`（浏览器推流）、`multicast`（组播）、`local_mic`（板载麦克风）、`offline`（文件转写）、`unknown`（旧版 `spacemit-asr-lane*` 文件） |
| `meetings[].bytes` | integer | 文件大小（字节） |
| `meetings[].mtime` | integer | 最后修改时间（Unix 秒） |
| `meetings[].mtime_iso` | string | 最后修改时间（ISO-8601 本地时间字符串） |
| `meetings[].line_count` | integer | 正文有效行数（不含空行和 `#` 注释行） |
| `meetings[].has_summary` | boolean | 是否已生成会议纪要 |
| `meetings[].transcript_url` | string | 全文获取路径 |
| `meetings[].summary_url` | string | 纪要获取路径 |
| `meetings[].speaker_count` | integer | 从文件头注释解析出的说话人数量 |
| `meetings[].speakers` | array | 说话人统计列表，元素为 `{"id": "S1", "utterances": 28}`（无注释时 `utterances` 为 `null`） |
| `meetings[].preview` | string | 正文前 160 字预览 |
| `meetings[].summary_provider` | string \| null | 可选。仅 `has_summary=true` 时存在，纪要生成后端标识 |
| `meetings[].summary_preview` | string | 可选。仅 `has_summary=true` 时存在，纪要前 120 字预览 |

```json
{
  "total": 1,
  "limit": 50,
  "offset": 0,
  "meetings": [
    {
      "id": "multicast-lane0-20261117-1430",
      "filename": "multicast-lane0-20261117-1430.txt",
      "title": "multicast-lane0-20261117-1430",
      "source": "multicast",
      "bytes": 2048,
      "mtime": 1763361000,
      "mtime_iso": "2026-11-17T14:30:00",
      "line_count": 28,
      "has_summary": true,
      "transcript_url": "/v1/transcripts/multicast-lane0-20261117-1430.txt",
      "summary_url": "/v1/transcripts/multicast-lane0-20261117-1430.txt/summary",
      "speaker_count": 1,
      "speakers": [{"id": "S1", "utterances": 28}],
      "preview": "我们今天讨论一下进度……",
      "summary_provider": "llama",
      "summary_preview": "本次会议讨论了项目进度……"
    }
  ]
}
```

### `GET /v1/transcripts/{filename}`

获取指定转写文件的全文内容。

**路径参数与查询参数**

| 参数 | 位置 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `filename` | Path | string | - | 转写文件名（须为服务端 `transcripts` 目录下的合法 `.txt` 文件名） |
| `format` | Query | string | `"text"` | `"text"` 返回纯文本文件下载；`"json"` 返回元信息 + 全文的 JSON 对象 |

**响应（`200 OK`）**

- `format=text`：`Content-Type: text/plain; charset=utf-8`，返回文件内容。
- `format=json`：返回 `meetings[]` 项的元信息字段（不含 `preview`，含 `speaker_count` / `speakers`），并额外包含：

| 字段 | 类型 | 说明 |
|------|------|------|
| `text` | string | 转写文件完整文本内容 |

**错误响应**：`400`（非法文件名或 `format` 非 `text`/`json`）；`404`（文件不存在）。

### `GET /v1/transcripts/{filename}/summary`

读取已缓存的会议纪要 JSON（不触发重新推理）。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `summary` | string | 纪要正文 |
| `text` | string | 同 `summary`（兼容字段） |
| `provider` | string | 生成后端：`llama` / `local` / `disabled` / `skipped` / `error` 等 |
| `reason` | string | 未生成或跳过的原因（正常生成时为空字符串） |
| `error` | string | 错误信息（无错误时为空字符串） |
| `regenerated` | boolean | 是否为强制重新生成 |
| `chunk_count` | integer | 纪要推理分块数 |
| `filename` | string | 对应的转写文件名 |

```json
{
  "summary": "本次会议讨论了项目进度……",
  "text": "本次会议讨论了项目进度……",
  "provider": "llama",
  "reason": "",
  "error": "",
  "regenerated": false,
  "chunk_count": 1,
  "filename": "multicast-lane0-20261117-1430.txt"
}
```

**错误响应**：`400`（非法文件名）；`404`（转写不存在，或尚未生成纪要）；`500`（纪要文件损坏）。

### `POST /v1/transcripts/{filename}/summary`

生成或重新生成会议纪要，并缓存到 `<output>/summaries/<filename>.summary.json`。

**请求体（JSON，可传 `{}`）**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `regenerate` | boolean | 否 | `false` | 是否强制重新生成 |
| `style` | string \| null | 否 | `null` | 自定义纪要风格提示词 |
| `temperature` | number \| null | 否 | `null` | 采样温度 |
| `random_temperature` | boolean | 否 | `false` | 是否在 `[min_temperature, max_temperature]` 内随机温度 |
| `min_temperature` | number | 否 | `0.25` | 随机温度下限 |
| `max_temperature` | number | 否 | `0.5` | 随机温度上限 |

**响应（`200 OK`）**：同 `GET /v1/transcripts/{filename}/summary` 的完整字段。

**错误响应**：

- `503`：`{"provider": "disabled", "reason": "summary disabled"}`（服务端未启用纪要）
- `500`：`{"detail": "summary generation failed: ..."}`

---

## 8. 声纹库管理（Speakers）

> 声纹相关接口要求服务端已启用声纹识别（`speaker.enabled = true`），否则返回 `503 {"detail": "声纹识别未启用"}`。注册或删除后自动热重载到各 lane，无需重启服务。

### `GET /v1/speakers`

查询声纹库中已注册的人员及声纹条数。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `enabled` | boolean | 声纹识别是否启用 |
| `speakers` | array | 已注册人员列表 |
| `speakers[].name` | string | 人员姓名 |
| `speakers[].count` | integer | 该人员已注册的声纹向量条数（每人最多保留 8 条） |

```json
{
  "enabled": true,
  "speakers": [
    {"name": "张三", "count": 3}
  ]
}
```

### `POST /v1/speakers`

上传一个或多个人的语音片段注册声纹。

**请求体（`multipart/form-data`）**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `name` | string | 是 | 人员姓名（长度 `1~64` 字符） |
| `files` | file[] | 是 | 1~8 个 WAV 文件（16-bit PCM，任意采样率/声道，服务端自动转为 16 kHz 单声道） |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | boolean | 固定为 `true` |
| `name` | string | 注册的人员姓名 |
| `enrolled` | integer | 本次成功提取并写入的声纹条数 |
| `total` | integer | 该人员当前声纹库中的总条数 |

```json
{"ok": true, "name": "张三", "enrolled": 2, "total": 5}
```

**错误响应**：`400`（姓名长度非法、文件数量不在 1~8、WAV 解析失败、音频过短或无声）；`503`（声纹未启用或声纹模型不可用）。

### `DELETE /v1/speakers/{name}`

删除指定人员的全部声纹。

**路径参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `name` | string | 人员姓名（URL 路径中需进行 URL 编码） |

**响应字段（`200 OK`）**

```json
{"ok": true, "name": "张三"}
```

**错误响应**：`404`（该人员声纹不存在）；`503`（声纹未启用）。

---

## 9. 词表与唤醒配置（Configuration）

### `GET /v1/config/words`

查询指定词表的当前内容。

**查询参数（Query）**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `kind` | string | 是 | 词表类型：`hotwords`（精修热词）、`sensitive`（敏感词）、`keywords`（KWS 唤醒词） |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `kind` | string | 词表类型 |
| `words` | string[] | 词条列表（`keywords` 返回还原后的中文词列表） |
| `count` | integer | 词条数量 |
| `file` | string | 词表文件在服务端的路径 |

```json
{"kind": "hotwords", "words": ["朗吉", "多流"], "count": 2, "file": "/opt/multi-stream-asr/config/hotwords.txt"}
```

### `PUT /v1/config/words`

整体替换指定词表并热更新（更新前自动备份旧文件，保留最近 5 份；失败自动回滚）。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `kind` | string | 是 | `hotwords` / `sensitive` / `keywords` |
| `words` | string[] | 是 | 词条列表。自动去除首尾空白、忽略空项并去重；单词长度 `<= 64` 字符，总数 `<= 200` |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | boolean | 固定为 `true` |
| `kind` | string | 词表类型 |
| `count` | integer | 更新后的词条数（`keywords` 为 token 行数） |
| `file` | string | 词表文件路径 |
| `note` | string | 生效范围说明（热词/敏感词即时生效；`keywords` 对新连接生效） |
| `backup` | string | 可选。旧文件备份路径（无旧文件时省略） |
| `lines` | string[] | 仅 `keywords` 返回：写入文件的 sherpa token 行（便于核对多音字读音） |

```json
{
  "ok": true,
  "kind": "hotwords",
  "count": 2,
  "file": "/opt/multi-stream-asr/config/hotwords.txt",
  "note": "精修热词即时生效；在线 Zipformer 热词需重启（默认关闭）",
  "backup": "/opt/multi-stream-asr/config/hotwords.txt.20261214100000.bak"
}
```

### `POST /v1/config/words/upload`

上传 UTF-8 文本文件整体替换词表（一行一词，忽略空行和 `#` 开头的注释行）。

**查询参数与表单字段**

| 参数 | 位置 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|------|--------|------|
| `kind` | Query | string | 是 | - | `hotwords` / `sensitive` / `keywords` |
| `raw` | Query | boolean | 否 | `false` | 仅对 `keywords` 有效：`true` 时直接接收含 `@` 的 sherpa 原生 token 行 |
| `file` | Form | file | 是 | - | UTF-8 文本文件，大小 `<= 1 MiB`，有效条目 `<= 5000` |

**响应字段（`200 OK`）**：同 `PUT /v1/config/words`，并额外包含 `filename`（上传的原始文件名）。

**错误响应**：`400`（未知 `kind`、文件过大、非 UTF-8 编码、单词超长/超量、`raw=true` 缺少 `@`、唤醒词含 KWS 词表外 token 等）。

### `GET /v1/config/wakeup`

查询唤醒后限时转写窗口配置。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `window_seconds` | number | 唤醒后持续转写的秒数（默认 `30.0`）；`0` 表示不限时 |
| `note` | string | 配置说明 |

```json
{"window_seconds": 30.0, "note": "唤醒后限时转写秒数；0 = 不限时"}
```

### `PUT /v1/config/wakeup`

更新唤醒后限时转写窗口，即时生效（含进行中的会话）。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `window_seconds` | number | 是 | 限时秒数，取值范围 `[0, 3600]`，不接受布尔值；`0` 表示不限时 |

**响应字段（`200 OK`）**

```json
{"ok": true, "window_seconds": 15.0, "note": "即时生效（含进行中的会话）；0 = 不限时"}
```

---

## 10. 模型与服务状态（Models & Service）

### `GET /health`

查询服务模型池、活跃会话、通道与唤醒模块状态。`/api/models/load` 和 `/api/models/unload` 成功时也返回相同的结构。

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `state` | string | 模型池状态机：`unloaded`、`loading`、`loaded`、`starting`、`running`、`stopping`、`stopped`、`unloading`、`fatal` |
| `active_sessions` | integer | 当前活跃识别会话数 |
| `max_sessions` | integer | 最大并发会话数（默认 `8`） |
| `alive_lanes` | integer | 当前存活的 lane 工作进程数 |
| `port` | integer | Web 服务监听端口 |
| `lanes` | integer | 配置的通道数 |
| `supported_lanes` | integer[] | 支持的通道数列表：`[1, 2, 3, 4, 5, 6, 7, 8]` |
| `kws` | object | 唤醒词检测模块状态 |
| `kws.enabled` | boolean | 是否配置启用 KWS |
| `kws.loaded` | boolean | KWS 模型是否已加载 |
| `kws.model_dir` | string | KWS 模型目录 |
| `kws.keywords_file` | string | 唤醒词表文件路径 |

```json
{
  "state": "loaded",
  "active_sessions": 0,
  "max_sessions": 8,
  "alive_lanes": 2,
  "port": 8000,
  "lanes": 2,
  "supported_lanes": [1, 2, 3, 4, 5, 6, 7, 8],
  "kws": {
    "enabled": true,
    "loaded": true,
    "model_dir": "/opt/multi-stream-asr/models/kws",
    "keywords_file": "/opt/multi-stream-asr/config/keywords.txt"
  }
}
```

### `POST /api/models/validate`

校验离线模型目录及必需文件是否存在，不实际加载模型。

**请求体（JSON，整体可选，可传 `{}`）**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `lanes` | integer \| null | 否 | 目标通道数（严格整数 `1~8`，拒绝布尔值）；缺省沿用当前配置 |
| `offline_model_id` | string \| null | 否 | 离线模型 ID：`qwen3-asr-1.7b-q40-lgstore`、`qwen3-asr-0.6b-q40`、`qwen3-asr-1.7b-q4km`、`qwen3-asr-1.7b-q40` |
| `offline_model_dir` | string \| null | 否 | 离线模型文件所在目录 |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `valid` | boolean | 模型文件是否完整有效 |
| `lanes` | integer | 校验后的通道数 |
| `offline_model_id` | string | 校验后的离线模型 ID |
| `model_dir` | string | 模型目录路径 |
| `missing_files` | string[] | 缺失的必需文件绝对路径列表（完整时为空数组 `[]`） |

```json
{
  "valid": true,
  "lanes": 2,
  "offline_model_id": "qwen3-asr-0.6b-q40",
  "model_dir": "/opt/multi-stream-asr/models/qwen3-asr-0.6b",
  "missing_files": []
}
```

**错误响应**：`422`（通道数越界或不支持的 `offline_model_id`）。

### `POST /api/models/load`

加载模型。若请求中的 `lanes` 或离线模型配置与当前不同，会整体重建 session 池（要求先卸载模型且停止所有组播任务）。

**请求体（JSON）**：同 `POST /api/models/validate`，所有字段可选。

**响应（`200 OK`）**：同 `GET /health` 的状态结构。

**错误响应**：

- `422`：配置非法
- `409`：`"unload models before changing lanes or offline model"` 或 `"stop multicast jobs before changing lanes or offline model"`

### `POST /api/models/unload`

卸载全部模型并释放资源。

**请求体**：无。

**响应（`200 OK`）**：同 `GET /health` 的状态结构。

**错误响应**：`409`（`"stop active sessions before unloading models"` 或 `"stop multicast jobs before unloading models"`）。

### `POST /reload`

OpenStore 换模回调接口。校验 `role` 与模型目录后，延迟触发本服务重启（`systemctl restart multi-stream-asr`），重启完成后按新模型路径加载。

**请求体（JSON）**

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `role` | string | 是 | 角色名：`streaming-asr`、`qwen3-asr`、`vad`、`kws`、`offline-asr`、`speaker`、`text-correction` |
| `version` | string \| null | 否 | 模型版本号 |
| `runtimePath` | string \| null | 否 | 模型运行目录；为空时读取 `current-roles.json` 中该 role 的路径 |

**响应字段（`200 OK`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | string | 固定为 `"restarting"` |
| `role` | string | 本次换模的角色名 |
| `model_dir` | string | 解析后的模型目录路径 |

```json
{"status": "restarting", "role": "streaming-asr", "model_dir": "/opt/models/zipformer-v2"}
```

**错误响应**：`400`（不支持的 role、无 `runtimePath`、目录下无模型文件）；`500`（`current-roles.json` 读写失败）。

### `GET /`

获取服务元信息（返回 JSON，不返回 HTML 页面）。

**响应字段（`200 OK`）**

```json
{
  "service": "multi-stream-asr",
  "api": "frontend-asr-api",
  "docs": "docs/frontend-asr-api.md",
  "test_page": "/test"
}
```

---

## 附录 A：与 OpenAI 官方 API 的差异对照

为方便已有 OpenAI SDK / 前端组件接入，以下列出本服务与 OpenAI 官方 API 的主要差异：

| 对比项 | OpenAI 官方 API | 本服务实现 | 接入建议 |
|--------|-----------------|------------|----------|
| **离线转写端点** | `POST /v1/audio/transcriptions` | 路径一致 | 可直接复用路径与 `file`、`response_format` 参数 |
| **离线转写响应** | `response_format="json"` 返回单个 JSON：`{"text": "..."}` | 返回 **`application/x-ndjson` 流**，依次输出 `status` → 多个 `transcript` → `finish`，完整文本在末行 `finish.text` | 需按行读取流并解析 JSON，取最后一行 `type=="finish"` 的 `text` 字段作为完整结果 |
| **实时转写协议** | Realtime API（`/v1/realtime`），音频以 Base64 封装在 JSON `input_audio_buffer.append` 中 | 独立 WS 端点 `/ws/stream`、`/ws/multicast`、`/ws/local_mic`；音频通过 **WebSocket Binary 帧**直接发送裸 PCM16 | 不要使用 OpenAI Realtime SDK 直连，按本文 [5.2 / 5.3](#5-实时转写realtime--websocket) 收发事件 |
| **实时转写结果事件** | `conversation.item.input_audio_transcription.delta` / `.completed` | `type: "transcript"`，通过 `sentence_id + revision` 去重，`is_partial` / `is_final` 区分中间结果与定稿，文本在 `segment.text` | 以 `(lane_id, sentence_id)` 为 key，用高 `revision` 覆盖低 `revision`；`is_final=true` 时定稿渲染 |
| **错误响应结构** | `{"error": {"message": "...", "type": "...", "param": null, "code": null}}` | 业务错误为 `{"detail": "..."}`；参数校验错误（422）为 `{"detail": [{"loc", "msg", "type", ...}]}`；离线转写流内错误为 `{"error": {"message": "..."}}` | 前端可统一封装：`const msg = body?.error?.message ?? (typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail))` |
| **鉴权方式** | 必须携带 `Authorization: Bearer <API_KEY>` | 默认无鉴权 | 内网直连无需 Token；公网/跨网段部署建议在反向代理层开启 Bearer 校验 |
