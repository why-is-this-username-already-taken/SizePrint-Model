#!/usr/bin/env python3
"""SizePrint V8 特征工具：60 维数值结构特征 + 60 细档软标签。

与 V7 的 24 维结构特征保持前 24 维语义一致，并追加 36 维更细的
格式/标点/行文统计特征。所有特征固定落在约 0~1 或 log 尺度，
Python 训练端与浏览器 JS 运行时按同一公式实现。
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

BIN_MIN_B = 1.24
BIN_MAX_B = 10000.0
NUM_BINS = 12
BIN_RATIO = (BIN_MAX_B / BIN_MIN_B) ** (1.0 / NUM_BINS)
BIN_EDGES_B = np.array(
    [BIN_MIN_B * (BIN_RATIO ** i) for i in range(NUM_BINS + 1)], dtype=np.float64
)
BIN_LOG_EDGES = np.log10(BIN_EDGES_B)


def _is_cjk_cp(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
    )


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i, xi in enumerate(np.ravel(x)):
        out.ravel()[i] = 0.5 * (1.0 + math.erf(float(xi) * inv_sqrt2))
    return out.reshape(np.shape(x))


NUMERIC_STRUCT_DIM_V8 = 60
NUM_FINE_BINS = 60
FINE_LOG_EDGES = np.linspace(float(BIN_LOG_EDGES[0]), float(BIN_LOG_EDGES[-1]), NUM_FINE_BINS + 1)
FINE_LOG_LO = FINE_LOG_EDGES[:-1]
FINE_LOG_WIDTH = FINE_LOG_EDGES[1:] - FINE_LOG_EDGES[:-1]
FINE_LOG_CENTER = 0.5 * (FINE_LOG_EDGES[:-1] + FINE_LOG_EDGES[1:])
FINE_LOG_WIDTH_SCALAR = float(FINE_LOG_WIDTH[0])  # 60 档等比，宽度完全一致

_RE_ASCII_WORDS = re.compile(r"[A-Za-z]+")
_RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)、]\s")
_RE_BLOCKQUOTE = re.compile(r"(?m)^\s*>\s?")
_RE_HR = re.compile(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_RE_TABLE_ROW = re.compile(r"(?m)^\s*\|.*\|\s*$")
_RE_ITALIC = re.compile(r"(?<!\*)\*(?!\*)[^*\n]+\*(?!\*)")
_RE_DIGIT_RUN = re.compile(r"\d+")
_RE_PARA_GAP = re.compile(r"\n[ \t]*\n")


def get_fine_bin_index(logp: float) -> int:
    idx = int(np.searchsorted(FINE_LOG_EDGES, float(logp), side="right") - 1)
    return int(np.clip(idx, 0, NUM_FINE_BINS - 1))


def fine_soft_bins(logp: float, sigma: float) -> np.ndarray:
    """把高斯不确定度积分到 60 个细档；公开标签 sigma=0 时为 one-hot。"""
    x = float(np.clip(logp, FINE_LOG_EDGES[0], FINE_LOG_EDGES[-1]))
    if sigma <= 1e-6:
        q = np.zeros(NUM_FINE_BINS, dtype=np.float32)
        q[get_fine_bin_index(x)] = 1.0
        return q
    sig = float(max(sigma, 0.08))
    z_hi = (FINE_LOG_EDGES[1:] - x) / sig
    z_lo = (FINE_LOG_EDGES[:-1] - x) / sig
    q = _norm_cdf(z_hi) - _norm_cdf(z_lo)
    q = np.maximum(q.astype(np.float64), 1e-9)
    q = q / q.sum()
    return q.astype(np.float32)


def build_numeric_struct_v8(text_norm: str, enc: dict) -> np.ndarray:
    """60 维数值结构特征。前 24 维与 V7 相同，后 36 维补充行文/格式信号。"""
    s = text_norm
    total_chars = len(s)
    ids = list(enc["head_ids"]) + list(enc["tail_ids"])
    token_count = max(len(ids), 1)
    stats = enc["stats"]
    lines_list = s.split("\n") if s else []
    lines = len(lines_list)
    window_chars = int(enc["window_chars"])
    window_ratio = window_chars / max(total_chars, 1)

    digits = sum(1 for ch in s if ch.isdigit())
    cjk = sum(1 for ch in s if _is_cjk_cp(ord(ch)))
    ascii_alpha = sum(1 for ch in s if ch.isascii() and ch.isalpha())
    ascii_upper = sum(1 for ch in s if "A" <= ch <= "Z" and ch.isascii())
    punct = sum(1 for ch in s if unicodedata.category(ch).startswith("P"))
    spaces = sum(1 for ch in s if ch.isspace())
    newlines = s.count("\n")
    nonascii = sum(1 for ch in s if ord(ch) > 127)

    headings = len(re.findall(r"(?m)^#{1,6}\s", s))
    bullets = len(re.findall(r"(?m)^\s*(?:[-*+]|\d+\.)\s", s))
    bold = s.count("**") // 2
    code_fence = s.count("```") // 3
    inline_code = len(re.findall(r"`[^`\n]+`", s))
    pipes = s.count("|")
    math_cnt = len(re.findall(r"\$\$|\\frac|\\sum|\\int|\\sqrt|\\boxed|\\begin\{", s))
    links = len(re.findall(r"\[[^\]]+\]\([^)]+\)", s))

    counts = Counter(ids)
    unique_ratio = len(counts) / max(token_count, 1)
    entropy = 0.0
    for c in counts.values():
        p = c / max(token_count, 1)
        entropy -= p * math.log(p + 1e-12)
    entropy_norm = entropy / max(math.log(17781), 1e-6)

    denom_chars = max(total_chars, 1)
    denom_lines = max(lines, 1)
    denom_tok = max(token_count, 1)

    # --- 原有 24 维 ---
    feats = [
        math.log1p(total_chars) / 10.0,
        math.log1p(token_count) / 10.0,
        math.log1p(lines) / 10.0,
        window_ratio,
        1.0 if enc["truncated"] else 0.0,
        min(1.0, (total_chars / denom_lines) / 200.0),
        digits / denom_chars,
        cjk / denom_chars,
        ascii_alpha / denom_chars,
        punct / denom_chars,
        spaces / denom_chars,
        newlines / denom_chars,
        min(1.0, headings / denom_lines * 5.0),
        min(1.0, bullets / denom_lines * 5.0),
        min(1.0, bold / denom_tok * 5.0),
        min(1.0, code_fence / denom_lines * 5.0),
        min(1.0, inline_code / denom_tok * 3.0),
        min(1.0, pipes / denom_chars * 5.0),
        min(1.0, math_cnt / denom_chars * 20.0),
        min(1.0, links / denom_tok * 5.0),
        unique_ratio,
        entropy_norm,
        float(stats["byte"]) / denom_tok,
        float(stats["special"]) / denom_tok,
    ]

    # --- 追加 36 维 ---
    combo_ratio = float(stats["combo"]) / denom_tok
    base_ratio = float(stats["base"]) / denom_tok

    sent_end = sum(s.count(x) for x in (".", "。", "!", "！", "?", "？"))
    clause = sum(s.count(x) for x in (",", "，", ";", "；", ":", "："))
    qe = sum(s.count(x) for x in ("?", "？", "!", "！"))
    quotes = sum(s.count(x) for x in ('"', "'", "“", "”", "‘", "’", "「", "」", "『", "』"))
    brackets = sum(s.count(x) for x in ("(", ")", "（", "）", "[", "]", "【", "】", "{", "}"))
    emoji = sum(
        1
        for ch in s
        if (0x1F000 <= ord(ch) <= 0x1FAFF) or (0x2600 <= ord(ch) <= 0x27BF)
    )
    ascii_words = _RE_ASCII_WORDS.findall(s)
    ascii_word_count = len(ascii_words)
    avg_ascii_word_len = ascii_alpha / max(ascii_word_count, 1)

    line_lens = [len(line) for line in lines_list]
    max_line_len = max(line_lens) if line_lens else 0
    short_line_ratio = sum(1 for x in line_lens if x <= 20) / denom_lines if lines else 0.0
    long_line_ratio = sum(1 for x in line_lens if x >= 120) / denom_lines if lines else 0.0
    blank_line_ratio = sum(1 for line in lines_list if not line.strip()) / denom_lines if lines else 0.0

    numbered = len(_RE_NUMBERED.findall(s))
    blockquotes = len(_RE_BLOCKQUOTE.findall(s))
    hr_lines = len(_RE_HR.findall(s))
    table_rows = len(_RE_TABLE_ROW.findall(s))
    italics = len(_RE_ITALIC.findall(s))

    trailing_space_lines = sum(1 for line in lines_list if line != line.rstrip()) if lines else 0
    first_line_len = line_lens[0] if line_lens else 0
    last_line_len = line_lens[-1] if line_lens else 0

    stripped_start = s.lstrip()
    opener_prefixes = (
        "Sure", "Certainly", "Of course", "Absolutely", "Here", "I can",
        "好的", "当然", "可以", "以下是",
    )
    opener_flag = 1.0 if stripped_start.startswith(opener_prefixes) else 0.0
    ends_q = 1.0 if s.rstrip().endswith(("?", "？")) else 0.0
    ends_code = 1.0 if s.rstrip().endswith("```") else 0.0

    nonempty_lines = [line.strip() for line in lines_list if line.strip()]
    repeated_line_ratio = (
        1.0 - len(set(nonempty_lines)) / max(len(nonempty_lines), 1)
        if nonempty_lines else 0.0
    )
    adj_dup = 0
    for a, b in zip(ids, ids[1:]):
        if a == b:
            adj_dup += 1
    adj_dup_ratio = adj_dup / max(len(ids) - 1, 1)

    digit_runs = len(_RE_DIGIT_RUN.findall(s))
    ellipsis = s.count("...") + s.count("…")
    emdash = s.count("—") + s.count("–") + s.count("--")
    paragraph_gaps = len(_RE_PARA_GAP.findall(s))
    char_diversity = len(set(s)) / denom_chars
    md_symbols = sum(s.count(ch) for ch in "#*_`|>~")

    feats.extend([
        combo_ratio,
        base_ratio,
        min(1.0, sent_end / denom_chars * 20.0),
        min(1.0, clause / denom_chars * 20.0),
        min(1.0, qe / denom_chars * 20.0),
        min(1.0, quotes / denom_chars * 10.0),
        min(1.0, brackets / denom_chars * 10.0),
        min(1.0, emoji / denom_chars * 20.0),
        min(1.0, ascii_upper / max(ascii_alpha, 1)),
        min(1.0, math.log1p(ascii_word_count) / 8.0),
        min(1.0, avg_ascii_word_len / 12.0),
        min(1.0, max_line_len / 500.0),
        short_line_ratio,
        long_line_ratio,
        blank_line_ratio,
        min(1.0, numbered / denom_lines * 5.0),
        min(1.0, blockquotes / denom_lines * 5.0),
        min(1.0, hr_lines / denom_lines * 5.0),
        min(1.0, table_rows / denom_lines * 5.0),
        min(1.0, italics / denom_tok * 5.0),
        min(1.0, trailing_space_lines / denom_lines * 5.0),
        min(1.0, first_line_len / 200.0),
        min(1.0, last_line_len / 200.0),
        opener_flag,
        ends_q,
        ends_code,
        repeated_line_ratio,
        adj_dup_ratio,
        min(1.0, digit_runs / denom_tok * 10.0),
        min(1.0, ellipsis / denom_chars * 50.0),
        min(1.0, emdash / denom_chars * 20.0),
        1.0 - nonascii / denom_chars,
        min(1.0, s.count("\t") / denom_chars * 20.0),
        min(1.0, paragraph_gaps / denom_lines * 5.0),
        char_diversity,
        min(1.0, md_symbols / denom_chars * 10.0),
    ])
    assert len(feats) == NUMERIC_STRUCT_DIM_V8, len(feats)
    return np.asarray(feats, dtype=np.float32)
