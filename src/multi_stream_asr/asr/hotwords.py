from __future__ import annotations

from difflib import SequenceMatcher
import logging
from pathlib import Path
import re

_logger = logging.getLogger(__name__)

_WORD_BEGIN = "▁"  # U+2581, sentencepiece 词首标记（英文 BPE 词带此前缀）
_CLEAN_MATCH_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]")

# 可选拼音支持：若环境装有 pypinyin，可用无声调模糊拼音召回 Zipformer 同音错字热词
try:
    from pypinyin import Style, lazy_pinyin

    def _to_pinyin_tokens(text: str) -> tuple[str, ...]:
        return tuple(
            tok.lower()
            for tok in lazy_pinyin(text, style=Style.NORMAL, errors="default")
            if tok.strip()
        )
except Exception:  # noqa: BLE401
    _to_pinyin_tokens = None


def load_hotwords(path: Path | str) -> list[str]:
    """读取人类可读热词表：UTF-8 一行一词，``#`` 开头为注释。

    文件不存在或为空时返回空列表 = 热词功能整体关闭。
    """
    path = Path(path)
    if not path.is_file():
        _logger.info("hotwords file not found: %s; hotwords disabled", path)
        return []
    words: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        words.append(line)
    _logger.info("hotwords loaded: %d entries from %s", len(words), path)
    return words


def _load_vocab(tokens_path: Path | str) -> set[str]:
    vocab: set[str] = set()
    for line in Path(tokens_path).read_text(encoding="utf-8").splitlines():
        line = line.rstrip("\n")
        if not line:
            continue
        # tokens.txt 每行 "<token> <id>"，token 本身不含空白
        token = line.rsplit(maxsplit=1)[0] if len(line.split()) > 1 else line
        vocab.add(token)
    return vocab


def _tokenize_ascii(segment: str, vocab: set[str]) -> list[str] | None:
    """纯 ASCII 词按 BPE 贪心最长匹配切分（模型英文词表为大写、词首带 ▁）。"""
    text = _WORD_BEGIN + segment.upper()
    tokens: list[str] = []
    i = 0
    while i < len(text):
        match = None
        for j in range(len(text), i, -1):
            piece = text[i:j]
            if piece in vocab:
                match = piece
                break
        if match is None:
            return None
        tokens.append(match)
        i += len(match)
    return tokens


def _tokenize_cjk(word: str, vocab: set[str], *, at_word_start: bool) -> list[str] | None:
    """中文按字切分（该双语模型的中文词表为单字 token）。"""
    tokens: list[str] = []
    for index, ch in enumerate(word):
        if ch in vocab:
            tokens.append(ch)
        elif index == 0 and at_word_start and (_WORD_BEGIN + ch) in vocab:
            tokens.append(_WORD_BEGIN + ch)
        else:
            return None
    return tokens


def tokenize_hotword(word: str, vocab: set[str]) -> list[str] | None:
    """把一条热词切成模型 token 序列；无法被词表覆盖时返回 None。"""
    tokens: list[str] = []
    for segment in word.split():
        if not segment:
            continue
        if segment.isascii():
            piece_tokens = _tokenize_ascii(segment, vocab)
        else:
            piece_tokens = _tokenize_cjk(segment, vocab, at_word_start=not tokens)
        if piece_tokens is None:
            return None
        tokens.extend(piece_tokens)
    return tokens or None


def build_sherpa_hotwords_file(
    words: list[str],
    tokens_path: Path | str,
    out_path: Path | str,
) -> Path | None:
    """把人类可读热词表转成 sherpa-onnx 要求的 token 化热词文件。

    sherpa-onnx 热词格式：一行一条热词，每条为其 BPE/CJK token 以空格分隔。
    无有效热词时返回 None（调用方应保持 greedy_search 直通）。
    """
    if not words:
        return None
    vocab = _load_vocab(tokens_path)
    lines: list[str] = []
    for word in words:
        tokens = tokenize_hotword(word, vocab)
        if tokens is None:
            _logger.warning(
                "hotword %r not covered by model vocab; skipped", word
            )
            continue
        lines.append(" ".join(tokens))
    if not lines:
        return None
    out_path = Path(out_path)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _logger.info("sherpa hotwords written: %d entries -> %s", len(lines), out_path)
    return out_path


def resolve_sherpa_hotwords(
    hotwords_file: Path | str,
    tokens_path: Path | str,
) -> tuple[Path | None, list[str]]:
    """读取热词表并生成 token 化文件，返回 (token化文件路径或None, 原始热词列表)。"""
    words = load_hotwords(hotwords_file)
    if not words:
        return None, []
    source = Path(hotwords_file)
    out_path = source.with_name(f"{source.stem}_bpe{source.suffix}")
    built = build_sherpa_hotwords_file(words, tokens_path, out_path)
    return built, words


def _normalize_match_text(text: str) -> str:
    return _CLEAN_MATCH_RE.sub("", text).lower()


def _fuzzy_pinyin_syllable(syllable: str) -> str:
    """将易混平翘舌与前后鼻音做轻度归约，提升同音错字热词召回。"""
    s = syllable.lower()
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    if s.endswith(("ang", "eng", "ing")):
        s = s[:-1]
    return s


def _score_hotword_relevance(
    hotword: str,
    prompt_norm: str,
    prompt_py: tuple[str, ...] | None,
    prompt_fuzzy_py: tuple[str, ...] | None,
) -> float:
    hw_norm = _normalize_match_text(hotword)
    if not hw_norm or not prompt_norm:
        return 0.0
    if hw_norm in prompt_norm:
        return 1.0

    best = 0.0
    if _to_pinyin_tokens is not None and prompt_py:
        hw_py = _to_pinyin_tokens(hw_norm)
        n = len(hw_py)
        if n > 0 and len(prompt_py) >= n:
            for i in range(len(prompt_py) - n + 1):
                window = prompt_py[i : i + n]
                if window == hw_py:
                    return 0.95
                exact_hits = sum(1 for a, b in zip(hw_py, window) if a == b)
                if exact_hits * 2 >= n and (n >= 3 or exact_hits >= 1):
                    best = max(best, 0.65 + 0.25 * (exact_hits / n))
            if best < 0.90 and prompt_fuzzy_py:
                hw_fuzzy = tuple(_fuzzy_pinyin_syllable(p) for p in hw_py)
                for i in range(len(prompt_fuzzy_py) - n + 1):
                    window = prompt_fuzzy_py[i : i + n]
                    if window == hw_fuzzy:
                        best = max(best, 0.90)
                        break
                    fuzzy_hits = sum(1 for a, b in zip(hw_fuzzy, window) if a == b)
                    if n >= 2 and fuzzy_hits * 2 >= n and (n >= 3 or fuzzy_hits == n):
                        best = max(best, 0.60 + 0.22 * (fuzzy_hits / n))

    # 字符级/英文拼写兜底（无 pypinyin 或中英混合词同样有效）
    m = len(hw_norm)
    if hw_norm.isascii():
        if m >= 2 and len(prompt_norm) >= m:
            for i in range(len(prompt_norm) - m + 1):
                ratio = SequenceMatcher(None, hw_norm, prompt_norm[i : i + m]).ratio()
                if ratio >= 0.72:
                    best = max(best, 0.60 + 0.30 * ratio)
    else:
        hw_chars = set(hw_norm)
        overlap = len(hw_chars & set(prompt_norm))
        if m == 2 and overlap >= 1:
            best = max(best, 0.55 if overlap == 1 else 0.85)
        elif m >= 3 and overlap * 2 >= m:
            best = max(best, 0.55 + 0.30 * (overlap / m))
    return best


def select_relevant_hotwords(
    hotwords: tuple[str, ...] | list[str],
    *,
    prompt: str,
    audio_seconds: float = 2.0,
    recent_hotwords: tuple[str, ...] | list[str] = (),
    max_words: int = 12,
    inline_threshold: int = 16,
    short_audio_seconds: float = 1.0,
    short_audio_max_words: int = 8,
) -> tuple[str, ...]:
    """按当前句首遍草稿与音频时长动态筛选最相关热词子集。

    目的：
    1. 避免长热词表 + 短音频触发 Qwen3-ASR 1.7B 返空（需二次无热词重跑）；
    2. 降低无关热词过多带来的过度偏置/幻觉替换；
    3. 保留上一句命中的热点术语（跨句一致性）。
    """
    deduped: list[str] = []
    seen: set[str] = set()
    for w in hotwords:
        s = str(w).strip()
        if s and s not in seen:
            seen.add(s)
            deduped.append(s)
    if not deduped:
        return ()

    is_short = audio_seconds < short_audio_seconds
    if not is_short and len(deduped) <= inline_threshold:
        return tuple(deduped)
    if is_short and len(deduped) <= short_audio_max_words:
        return tuple(deduped)

    prompt_norm = _normalize_match_text(prompt)
    prompt_py = _to_pinyin_tokens(prompt_norm) if (_to_pinyin_tokens and prompt_norm) else None
    prompt_fuzzy_py = (
        tuple(_fuzzy_pinyin_syllable(p) for p in prompt_py) if prompt_py else None
    )

    scored: list[tuple[float, int, str]] = []
    for idx, word in enumerate(deduped):
        score = _score_hotword_relevance(word, prompt_norm, prompt_py, prompt_fuzzy_py)
        if score > 0.0:
            scored.append((score, -idx, word))
    scored.sort(reverse=True)

    cap = min(max_words, short_audio_max_words) if is_short else max(1, max_words)
    selected: list[str] = []
    selected_set: set[str] = set()

    for _score, _neg_idx, word in scored:
        if len(selected) >= cap:
            break
        selected.append(word)
        selected_set.add(word)

    # 补充上一句已命中的上下文热词（最多占 3 个槽位，短音频最多 2 个）
    recent_cap = 2 if is_short else 3
    recent_added = 0
    for word in recent_hotwords:
        if len(selected) >= cap or recent_added >= recent_cap:
            break
        if word in seen and word not in selected_set:
            selected.append(word)
            selected_set.add(word)
            recent_added += 1

    # 非短音频且整句未命中任何热词时，保留词表最前面少量核心词（用户常把主题词排前面）
    if not selected and not is_short:
        fallback_cap = min(cap, 6)
        selected.extend(deduped[:fallback_cap])

    return tuple(selected)


def extract_matched_hotwords(
    text: str,
    hotwords: tuple[str, ...] | list[str],
    *,
    limit: int = 4,
) -> tuple[str, ...]:
    """从本句定稿文本中提取实际出现的热词，供下一句作为上下文术语优先保留。"""
    norm_text = _normalize_match_text(text)
    if not norm_text or not hotwords:
        return ()
    matched: list[str] = []
    for w in hotwords:
        wn = _normalize_match_text(str(w))
        if wn and wn in norm_text and str(w) not in matched:
            matched.append(str(w))
            if len(matched) >= limit:
                break
    return tuple(matched)
