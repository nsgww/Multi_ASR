"""纯 Python BERT WordPiece tokenizer，供板卡 CSC 服务使用。

只读 ``vocab.txt``，不依赖 transformers/torch。分词规则复刻 BertNormalizer +
BertPreTokenizer + WordPiece，对中文逐字切分。
"""

from __future__ import annotations

import unicodedata
from pathlib import Path


def _is_control(char: str) -> bool:
    if char in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(char).startswith("C")


def _is_whitespace(char: str) -> bool:
    if char in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(char) == "Zs"


def _is_cjk(codepoint: int) -> bool:
    return (
        0x4E00 <= codepoint <= 0x9FFF
        or 0x3400 <= codepoint <= 0x4DBF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x2F800 <= codepoint <= 0x2FA1F
    )


def clean_text(text: str) -> str:
    output: list[str] = []
    for char in text:
        codepoint = ord(char)
        if codepoint == 0 or codepoint == 0xFFFD or _is_control(char):
            continue
        output.append(" " if _is_whitespace(char) else char)
    return "".join(output)


def _split_cjk_chars(text: str) -> str:
    output: list[str] = []
    for char in text:
        if _is_cjk(ord(char)):
            output.extend((" ", char, " "))
        else:
            output.append(char)
    return "".join(output)


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def normalize_text(text: str) -> str:
    return _strip_accents(_split_cjk_chars(clean_text(text)).lower())


def _basic_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in text.split():
        current = ""
        for char in word:
            category = unicodedata.category(char)
            if category.startswith("P"):
                if current:
                    tokens.append(current)
                    current = ""
                tokens.append(char)
            elif current:
                current += char
            else:
                current = char
        if current:
            tokens.append(current)
    return tokens


class BertWordPieceTokenizer:
    def __init__(self, vocab_path: str | Path) -> None:
        self.vocab: dict[str, int] = {}
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                token = line.rstrip("\n")
                if token:
                    self.vocab[token] = index
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)

    def _longest_prefix(self, chars: list[str], start: int) -> tuple[str | None, int]:
        end = len(chars)
        while end > start:
            token = "".join(chars[start:end])
            if token in self.vocab:
                return token, end
            end -= 1
        return None, start

    def _wordpiece(self, token: str) -> list[str]:
        chars = list(token)
        if not chars:
            return []
        first, end = self._longest_prefix(chars, 0)
        if first is None:
            return ["[UNK]"]
        pieces = [first]
        start = end
        while start < len(chars):
            sub, next_end = self._longest_prefix(chars, start)
            if sub is None:
                return ["[UNK]"]
            pieces.append("##" + sub)
            start = next_end
        return pieces

    def tokenize(self, text: str) -> list[int]:
        tokens: list[int] = [self.cls_id]
        for piece in _basic_tokenize(normalize_text(text)):
            for subword in self._wordpiece(piece):
                tokens.append(self.vocab.get(subword, self.unk_id))
        tokens.append(self.sep_id)
        return tokens

    def decode(self, ids: list[int]) -> str:
        """把预测 token id 转回文本；跳过 [CLS]/[SEP]/[PAD]/[UNK]，合并 ## 前缀。"""
        pieces: list[str] = []
        for token_id in ids:
            token = self.id_to_token(token_id)
            if token in ("[CLS]", "[SEP]", "[PAD]", "[UNK]"):
                continue
            if token.startswith("##"):
                if pieces:
                    pieces[-1] += token[2:]
                else:
                    pieces.append(token[2:])
            else:
                pieces.append(token)
        return "".join(pieces)

    _inverse: dict[int, str] | None = None

    def id_to_token(self, token_id: int) -> str:
        if BertWordPieceTokenizer._inverse is None:
            BertWordPieceTokenizer._inverse = {
                index: token for token, index in self.vocab.items()
            }
        return BertWordPieceTokenizer._inverse.get(token_id, "[UNK]")
