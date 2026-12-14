from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import yaml

# 纯口语填充/无意义噪声整行（预处理时过滤，避免浪费 ctx 与带偏小模型）
_FILLER_LINE_RE = re.compile(
    r"^[嗯啊哦呃额哼唉哎嘿嘻咳啧哈呵嘛呢吧呀啦哇喂\s，。？！、：；,.?!;…—-]+$"
)
# 识别常见说话人前缀：[张三] 内容 / [S1] 内容 / 张三：内容 / S1: 内容
_SPEAKER_LINE_RE = re.compile(
    r"^(?:\[([^\[\]\n]{1,24})\]\s*|([\u4e00-\u9fa5A-Za-z0-9_]{1,16})[：:]\s*)(.+)$"
)


DEFAULT_SUMMARY_PROMPT_TEMPLATE = """\
/no_think
你是语音内容摘要助手。请根据转写文本生成中文核心内容总结。

目标：
让读者快速掌握音频在讲什么、关键观点、完整要点与结论。

要求：
1. 只基于原文，不得补充、推测或篡改数字、日期与专有名词
2. 必须归纳总结，不逐句复述，去除口语、重复、无意义填充
3. 抓取核心信息：主题、关键观点、发生了什么、讨论了什么
4. 保留关键事实：人名、品牌、事项、结论、决定、问题、时间；若原文含说话人标签（如张三/S1），关键观点与待办请保留发言人
5. 若原文有编号方法/步骤/清单，必须完整保留全部条目，每条只用一句短话
6. 优先短句列表、不要长段落；长内容控制在 500-800 字，短内容按实际信息量精炼输出，绝不凑字数
7. 商业合作/广告植入如有，单独用一条简要说明，不要当成会议待办

输出格式：
- **主题**：一句话
- **核心观点**：1-3句
- **要点**：
  1. ...
  2. ...
  （按原文完整列出）
- **结论**：如有
- **其他**：商业植入/补充信息（如有）

转写内容：
{text}
"""

DEFAULT_CHUNK_PROMPT_TEMPLATE = """\
/no_think
你是语音内容摘要助手。这是长音频的其中一段转写，请只总结本段。

要求：
1. 只基于本段原文，不得补充、推测或篡改数字与专有名词
2. 用短句要点列表，去掉口语和重复；若含说话人标签，保留关键结论的发言人
3. 若本段出现编号方法/步骤，保留编号与要点（一句一条）
4. 本段摘要控制在 250 字以内，不要写主题/结论套话

输出格式：
- ...
- ...

本段转写：
{text}
"""

DEFAULT_MERGE_PROMPT_TEMPLATE = """\
/no_think
你是语音内容摘要助手。下面是同一段音频按时间顺序切分后得到的分段摘要，请合并为一份完整中文总结。

要求：
1. 只基于分段摘要，不得补充或推测
2. 去重合并（注意消除相邻分段重叠部分的重复要点），保持时间/逻辑顺序
3. 编号方法、步骤、清单必须完整保留，不得因合并而丢掉后半段
4. 去除口语、重复与互相矛盾的冗余表述，保留关键发言人、数字与结论
5. 商业合作/广告植入如有，单独一条简要说明
6. 长内容控制在 500-800 字，短内容精炼输出不凑字数
7. 输出结构：主题、核心观点、要点、结论、其他（如有）

分段摘要：
{text}
"""


@dataclass(frozen=True)
class SummaryConfig:
    enabled: bool = True
    provider: str = "llama"
    offline_enabled: bool = True
    realtime_enabled: bool = True
    auto_start: bool = True
    base_url: str = ""
    api_key: str = ""
    model: str = "Qwen3.5-2B-Q4_0"
    model_path: Path = field(
        default_factory=lambda: Path(
            "/var/lib/llm-sdk/models/llm/Qwen3.5-2B-Q4_0.gguf"
        )
    )
    llama_server_bin: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 8070
    ctx_size: int = 8192
    num_threads: int = 6
    n_gpu_layers: int = 0
    temperature: float = 0.2
    # 采样惩罚（gemma 等易退化模型需要；None 表示不发送该参数）
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    # 单次 LLM 请求超时（秒）。边端 CPU 解码慢，但应远小于“假死”
    timeout: int = 240
    # 分块粒度：需与 ctx_size 匹配，避免超上下文触发 400 或被静默截断
    max_input_chars: int = 6000
    # 相邻分块尾部按行重叠字符数，保护跨块编号清单与完整语义
    chunk_overlap_chars: int = 200
    # 终稿/单段全文摘要的最大生成长度；边端 ~15-20 tok/s，768≈40s
    max_tokens: int = 768
    # 分段摘要更短，加快 map 阶段；<=0 表示复用 max_tokens
    chunk_max_tokens: int = 384
    min_text_chars: int = 20
    realtime_min_chars: int = 80
    fallback_on_error: bool = True
    enable_thinking: bool = False
    transcript_dir: str = "outputs/transcripts"
    language: str = "zh"
    prompt: str = ""
    prompt_template: str = DEFAULT_SUMMARY_PROMPT_TEMPLATE
    chunk_prompt_template: str = DEFAULT_CHUNK_PROMPT_TEMPLATE
    merge_prompt_template: str = DEFAULT_MERGE_PROMPT_TEMPLATE
    # 模型自带的 system prompt（如会议助理微调模型的 system_prompt.txt）。
    # 设置后请求改为 system+user 两段消息，user 内容为转写原文。
    system_prompt: str = ""
    # 从该文件读取 system prompt（优先级低于直接配置的 system_prompt 文本）
    system_prompt_path: str = ""

    def __post_init__(self) -> None:
        if self.provider not in {"local", "llama", "openai", "ollama"}:
            raise ValueError(f"unsupported summary provider: {self.provider}")

    @property
    def base_url_or_default(self) -> str:
        if self.base_url:
            return self.base_url
        return f"http://{self.host}:{self.port}"

    @property
    def effective_max_input_chars(self) -> int:
        """结合 ctx_size 与 max_tokens 计算输入安全字符上限，避免撑爆上下文窗。"""
        configured = max(500, int(self.max_input_chars))
        if self.provider != "llama" or self.ctx_size <= 0:
            return configured
        # 预留 prompt 模板 + 输出预算 + 安全余量（Qwen3.5 中文保守按 1.05 字/token）
        prompt_overhead_tokens = max(
            450,
            len(self.system_prompt or self.prompt_template) // 2 + 128,
        )
        available_tokens = max(
            512,
            self.ctx_size - max(self.max_tokens, 256) - prompt_overhead_tokens,
        )
        safe_chars = max(500, int(available_tokens * 1.05))
        return min(configured, safe_chars)

    def build_prompt(
        self,
        text: str,
        style: str | None = None,
        *,
        partial: bool = False,
    ) -> str:
        # 有 system prompt 时（会议助理类微调模型），user 消息只放转写原文
        clipped = text[: self.effective_max_input_chars]
        if self.system_prompt:
            return clipped
        if partial:
            template = self.chunk_prompt_template or DEFAULT_CHUNK_PROMPT_TEMPLATE
        else:
            template = self.prompt_template or DEFAULT_SUMMARY_PROMPT_TEMPLATE
        if style and not partial:
            style_instruction = self._style_instruction(style)
            if style_instruction:
                template = self._inject_style(template, style_instruction)
        return template.format(text=clipped)

    def build_merge_prompt(
        self, partials: list[str], style: str | None = None
    ) -> str:
        numbered = "\n\n".join(
            f"【分段摘要 {idx}】\n{part.strip()}"
            for idx, part in enumerate(partials, start=1)
            if part and part.strip()
        )
        clipped = numbered[: self.effective_max_input_chars]
        if self.system_prompt:
            return (
                "请将以下分段摘要合并为一份完整总结，保留全部要点且去重：\n\n"
                + clipped
            )
        template = self.merge_prompt_template or DEFAULT_MERGE_PROMPT_TEMPLATE
        if style:
            style_instruction = self._style_instruction(style)
            if style_instruction:
                template = self._inject_style(template, style_instruction)
        return template.format(text=clipped)

    @staticmethod
    def _style_instruction(style: str) -> str:
        mapping = {
            "concise": "请尽量简洁，控制在3条要点以内。",
            "detailed": "请给出更详细的总结，方法/步骤类内容必须完整保留全部条目。",
            "action_items": "请重点提炼待办事项和责任人。",
            "meeting_minutes": "请按会议纪要格式输出，包含议题、结论、待办；若原文不是会议，仍按内容结构完整归纳，不要虚构待办。",
        }
        return mapping.get(style, "")

    @staticmethod
    def _inject_style(template: str, instruction: str) -> str:
        marker = "要求："
        if marker in template:
            return template.replace(marker, f"额外要求：\n{instruction}\n\n{marker}", 1)
        return f"{instruction}\n\n{template}"


def preprocess_transcript_for_summary(
    text: str,
    *,
    max_merged_turn_chars: int = 240,
) -> str:
    """面向 2B 摘要模型的转写轻量清洗与同说话人连续短句归并。

    - 过滤纯语气词/空标点噪声行；
    - 去除相邻完全重复的转写行；
    - 合并同一说话人连续发言到自然段落（减少冗余标签 token、避免模型逐句复述）。
    """
    if not text or not text.strip():
        return ""

    cleaned_entries: list[tuple[str | None, str]] = []
    prev_body = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        speaker: str | None = None
        body = line
        m = _SPEAKER_LINE_RE.match(line)
        if m:
            speaker = (m.group(1) or m.group(2) or "").strip()
            body = m.group(3).strip()
        if not body or _FILLER_LINE_RE.match(body):
            continue
        if body == prev_body and (
            not cleaned_entries or cleaned_entries[-1][0] == speaker
        ):
            continue
        prev_body = body

        if (
            speaker is not None
            and cleaned_entries
            and cleaned_entries[-1][0] == speaker
            and len(cleaned_entries[-1][1]) + len(body) + 1 <= max_merged_turn_chars
        ):
            prev_spk, prev_txt = cleaned_entries[-1]
            sep = "" if prev_txt.endswith(("。", "！", "？", "，", "；", ".", "!", "?")) else "，"
            cleaned_entries[-1] = (prev_spk, f"{prev_txt}{sep}{body}")
        else:
            cleaned_entries.append((speaker, body))

    if not cleaned_entries:
        return text.strip()

    out_lines: list[str] = []
    for speaker, body in cleaned_entries:
        if speaker is not None:
            out_lines.append(f"{speaker}：{body}")
        else:
            out_lines.append(body)
    return "\n".join(out_lines)


def split_transcript_chunks(
    text: str,
    max_chars: int,
    *,
    overlap_chars: int = 0,
) -> list[str]:
    """按行优先切分转写，保证每块不超过 max_chars，全文不丢弃；支持按行尾部重叠。"""
    normalized = text.strip()
    if not normalized:
        return []
    if max_chars <= 0 or len(normalized) <= max_chars:
        return [normalized]

    effective_overlap = max(0, min(int(overlap_chars), max_chars // 6))
    lines = normalized.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def take_tail_overlap(buf: list[str]) -> tuple[list[str], int]:
        if effective_overlap <= 0 or not buf:
            return [], 0
        tail: list[str] = []
        total = 0
        for item in reversed(buf):
            if not item:
                continue
            item_cost = len(item) + (1 if tail else 0)
            if tail and total + item_cost > effective_overlap:
                break
            if not tail and len(item) > effective_overlap:
                break
            tail.append(item)
            total += item_cost
        tail.reverse()
        return tail, total

    def flush(*, carry_overlap: bool) -> None:
        nonlocal current, current_len
        if not current:
            return
        chunks.append("\n".join(current).strip())
        if carry_overlap:
            current, current_len = take_tail_overlap(current)
        else:
            current = []
            current_len = 0

    for raw_line in lines:
        line = raw_line.rstrip()
        # 空行作为软分隔，保留可读性
        piece = line if line else ""
        add_len = len(piece) + (1 if current else 0)
        if piece and len(piece) > max_chars:
            flush(carry_overlap=False)
            step = max(1, max_chars - effective_overlap)
            start = 0
            while start < len(piece):
                chunks.append(piece[start : start + max_chars])
                if start + max_chars >= len(piece):
                    break
                start += step
            continue
        if current and current_len + add_len > max_chars:
            flush(carry_overlap=True)
            add_len = len(piece) + (1 if current else 0)
            # 若重叠行加上当前行仍超出 max_chars，放弃本轮重叠避免死循环
            if current and current_len + add_len > max_chars:
                current = []
                current_len = 0
                add_len = len(piece)
        if not piece and not current:
            continue
        current.append(piece)
        current_len += add_len

    flush(carry_overlap=False)
    return [c for c in chunks if c]


def load_summary_config(path: str | Path | None = None) -> SummaryConfig:
    if path is None:
        path = Path("summary.yaml")
    config_path = Path(path)
    if not config_path.is_file():
        return SummaryConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "summary" not in raw:
        return SummaryConfig()
    summary = raw["summary"]
    if not isinstance(summary, dict):
        return SummaryConfig()

    kwargs: dict[str, Any] = {}
    for key in (
        "enabled",
        "provider",
        "offline_enabled",
        "realtime_enabled",
        "auto_start",
        "base_url",
        "api_key",
        "model",
        "llama_server_bin",
        "host",
        "port",
        "ctx_size",
        "num_threads",
        "n_gpu_layers",
        "temperature",
        "repeat_penalty",
        "presence_penalty",
        "timeout",
        "max_input_chars",
        "chunk_overlap_chars",
        "max_tokens",
        "chunk_max_tokens",
        "min_text_chars",
        "realtime_min_chars",
        "fallback_on_error",
        "enable_thinking",
        "transcript_dir",
        "language",
        "prompt",
        "prompt_template",
        "chunk_prompt_template",
        "merge_prompt_template",
        "system_prompt",
        "system_prompt_path",
    ):
        if key in summary:
            kwargs[key] = summary[key]
    if "model_path" in summary:
        kwargs["model_path"] = Path(summary["model_path"])

    cfg = SummaryConfig(**kwargs)
    if not cfg.system_prompt and cfg.system_prompt_path:
        path = Path(cfg.system_prompt_path)
        if path.is_file():
            cfg = SummaryConfig(
                **{**cfg.__dict__, "system_prompt": path.read_text(encoding="utf-8")}
            )
    return cfg
