#!/usr/bin/env python3
"""SizePrint v7 数据层：标签软分档、双边距离目标、文本结构特征与数据读取。

要点：
- 12 档边界：1.24B–10T 等比切 12 档（每档 ×2.116）
- 公开参数：硬档位目标，样本权重 1.0
- 估算参数：高斯软档位目标（跨档平滑），权重 中置信 0.9 / 低置信 0.8
- 档内距离：u_low = 离下界比例，u_high = 1 - u_low（以对数刻度算）
- 24 维数值结构特征 + 4 维格式嵌入 + 4 维语言嵌入 = 32 维
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re
import struct
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # 允许仅构建缓存时不装 torch
    torch = None
    Dataset = object  # type: ignore

BIN_MIN_B = 1.24
BIN_MAX_B = 10000.0
NUM_BINS = 12
BIN_RATIO = (BIN_MAX_B / BIN_MIN_B) ** (1.0 / NUM_BINS)
BIN_EDGES_B = np.array([BIN_MIN_B * (BIN_RATIO ** i) for i in range(NUM_BINS + 1)], dtype=np.float64)
BIN_LOG_EDGES = np.log10(BIN_EDGES_B)
BIN_LOG_LO = BIN_LOG_EDGES[:-1]
BIN_LOG_WIDTH = BIN_LOG_EDGES[1:] - BIN_LOG_EDGES[:-1]

DATASET_NAMES = [
    "agent-arena-10k",
    "arena-human-preference-140k",
    "arena-human-preference-100k",
    "arena-human-preference-55k",
    "lmsys-chatbot-arena-conversations",
    "arena-expert-5k",
    "arena-hard-auto",
    "agent-arena-alignment",
    "details_HuggingFaceTB__SmolLM2-1.7B-Instruct",
    "details_meta-llama__Llama-3.2-1B-Instruct",
]
DATASET_TO_ID = {n: i for i, n in enumerate(DATASET_NAMES)}

CONFIDENCE_WEIGHTS = {"public": 1.0, "medium": 0.9, "low": 0.8}
LENGTH_EDGES = np.array([0, 50, 150, 400, 1000, 2500, 6000, 12000], dtype=np.int64)

FORMAT_CLASSES = 8
LANGUAGE_CLASSES = 8
NUMERIC_STRUCT_DIM = 24


def _is_nan(v) -> bool:
    try:
        return bool(pd.isna(v))
    except Exception:
        return v is None


def get_bin_index(logp: float) -> int:
    idx = int(np.searchsorted(BIN_LOG_EDGES, float(logp), side="right") - 1)
    return int(np.clip(idx, 0, NUM_BINS - 1))


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    # 用 math.erf 的向量化封装，避免额外依赖 scipy
    out = np.empty_like(x, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i, xi in enumerate(np.ravel(x)):
        out.ravel()[i] = 0.5 * (1.0 + math.erf(float(xi) * inv_sqrt2))
    return out.reshape(np.shape(x))


def soft_bin_probs(logp: float, sigma: float) -> np.ndarray:
    """把高斯不确定度按档位边界积分成 12 档软标签。"""
    if sigma <= 1e-6:
        q = np.zeros(NUM_BINS, dtype=np.float32)
        q[get_bin_index(logp)] = 1.0
        return q
    sigma = float(max(sigma, 0.08))
    z_hi = (BIN_LOG_EDGES[1:] - logp) / sigma
    z_lo = (BIN_LOG_EDGES[:-1] - logp) / sigma
    q = _norm_cdf(z_hi) - _norm_cdf(z_lo)
    q = np.maximum(q.astype(np.float64), 1e-7)
    q = q / q.sum()
    return q.astype(np.float32)


_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([KkMmBbTt]?)")
_UNIT_TO_B = {"": 1.0, "b": 1.0, "k": 1e-6, "m": 1e-3, "t": 1000.0}


def parse_size_to_b(num_str: str, unit: str = "") -> Optional[float]:
    try:
        v = float(num_str)
    except Exception:
        return None
    u = (unit or "").strip().lower()
    v *= _UNIT_TO_B.get(u, 1.0)
    return v if v > 0 else None


def parse_param_range(range_text: Optional[str]) -> Optional[Tuple[float, float]]:
    """解析类似 '940B–9.6T'、'20B 左右'、'560B / 56B active' 的范围。"""
    if _is_nan(range_text):
        return None
    s = str(range_text).strip()
    if not s:
        return None
    # 有连接号才当区间；'560B / 56B active' 只取第一个值（总参数）
    if any(sep in s for sep in ("–", "—", "~", "～", " - ")):
        parts = re.split(r"[–—~～]", s, maxsplit=1)
        if len(parts) == 2:
            m1 = _SIZE_RE.search(parts[0])
            m2 = _SIZE_RE.search(parts[1])
            if m1 and m2:
                v1 = parse_size_to_b(m1.group(1), m1.group(2) or m2.group(2))
                v2 = parse_size_to_b(m2.group(1), m2.group(2) or m1.group(2))
                if v1 and v2:
                    lo, hi = sorted((v1, v2))
                    if hi > lo > 0 and hi / lo < 1000:
                        return lo, hi
    m = _SIZE_RE.search(s)
    if m:
        v = parse_size_to_b(m.group(1), m.group(2))
        if v:
            return v, v
    return None


def sigma_for_estimate(confidence: str, range_text: Optional[str]) -> float:
    conf = (confidence or "low").lower()
    is_low = conf == "low"
    parsed = parse_param_range(range_text)
    if parsed:
        lo, hi = parsed
        if hi > lo:
            width = math.log10(hi) - math.log10(lo)
            sig = width / 2.56
            if is_low:
                sig = max(0.20, min(0.50, sig))
            else:
                sig = max(0.14, min(0.32, sig))
            return float(sig)
    # 单点或无法解析：按置信度给保守宽度
    if is_low:
        return 0.34 if not parsed else 0.30
    return 0.22 if not parsed else 0.20


def build_label_targets(
    params_total_b,
    est_params_total_b,
    est_confidence,
    est_params_range,
) -> Dict[str, object]:
    """根据公开/估算标签生成：目标 log10、档位、软标签、双边距离、权重。"""
    is_public = not _is_nan(params_total_b) and float(params_total_b) > 0
    if is_public:
        params_b = float(params_total_b)
        confidence = "public"
        weight = float(CONFIDENCE_WEIGHTS["public"])
        sigma = 0.0
    else:
        if _is_nan(est_params_total_b) or float(est_params_total_b) <= 0:
            raise ValueError("样本既没有公开参数也没有估算参数")
        params_b = float(est_params_total_b)
        confidence = str(est_confidence).lower() if not _is_nan(est_confidence) else "low"
        if confidence not in ("medium", "low"):
            confidence = "low"
        weight = float(CONFIDENCE_WEIGHTS.get(confidence, 0.8))
        sigma = sigma_for_estimate(confidence, est_params_range if not _is_nan(est_params_range) else None)

    raw_logp = float(math.log10(params_b))
    logp = float(np.clip(raw_logp, BIN_LOG_EDGES[0], BIN_LOG_EDGES[-1]))
    bin_idx = get_bin_index(logp)
    if is_public:
        q = np.zeros(NUM_BINS, dtype=np.float32)
        q[bin_idx] = 1.0
    else:
        q = soft_bin_probs(logp, sigma)
        # 估算标签中心所在档仍保持最大概率，避免高斯跨档时重心跑偏太多
        if q[bin_idx] < 0.05:
            q = 0.95 * q
            q[bin_idx] += 0.05
            q = (q / q.sum()).astype(np.float32)

    width = float(BIN_LOG_WIDTH[bin_idx])
    u = float(np.clip((logp - float(BIN_LOG_LO[bin_idx])) / max(width, 1e-8), 0.0, 1.0))
    return {
        "params_b": float(params_b),
        "target_log10": raw_logp,
        "target_log10_clipped": logp,
        "confidence": confidence,
        "weight": weight,
        "sigma": float(sigma),
        "bin_index": int(bin_idx),
        "soft_bins": [float(x) for x in q],
        "u_low": float(u),
        "u_high": float(1.0 - u),
    }


# ---------------------------------------------------------------------------
# 文本特征：24 维数值结构 + 格式/语言/长度辅助类别
# ---------------------------------------------------------------------------

def _is_cjk_cp(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
    )


def detect_format_class(norm: str) -> int:
    """0 plain, 1 markdown, 2 code, 3 table, 4 math, 5 list, 6 mixed technical, 7 empty。"""
    s = norm.strip()
    if not s:
        return 7
    code_fence = s.count("```")
    table_lines = len(re.findall(r"(?m)^\s*\|.*\|\s*$", s))
    math_cnt = len(re.findall(r"\$\$|\\frac|\\sum|\\int|\\sqrt|\\boxed|\\begin\{", s))
    heading = bool(re.search(r"(?m)^#{1,6}\s", s))
    bullet = bool(re.search(r"(?m)^\s*(?:[-*+]|\d+\.)\s", s))
    bold = "**" in s
    if code_fence >= 2 and math_cnt >= 2:
        return 6
    if code_fence >= 2 or "```" in s:
        return 2
    if table_lines >= 2 or s.count("|") >= 6:
        return 3
    if math_cnt >= 2:
        return 4
    if heading or bold:
        return 1
    if bullet:
        return 5
    return 0


def detect_language_class(norm: str) -> int:
    """0 zh, 1 en, 2 ja, 3 ko, 4 zh_en_mix, 5 other_cjk, 6 other, 7 empty。"""
    s = norm.strip()
    if not s:
        return 7
    n = max(len(s), 1)
    cjk = sum(1 for ch in s if _is_cjk_cp(ord(ch)))
    kana = sum(1 for ch in s if 0x3040 <= ord(ch) <= 0x30FF)
    hangul = sum(1 for ch in s if 0xAC00 <= ord(ch) <= 0xD7AF or 0x1100 <= ord(ch) <= 0x11FF)
    ascii_alpha = sum(1 for ch in s if ch.isascii() and ch.isalpha())
    if kana >= max(2, 0.04 * n):
        return 2
    if hangul >= max(2, 0.04 * n):
        return 3
    if cjk >= max(2, 0.08 * n):
        if ascii_alpha >= max(4, 0.15 * n):
            return 4
        return 0
    if ascii_alpha >= 0.25 * n:
        return 1
    if cjk > 0:
        return 4
    return 6


def length_class(total_chars: int) -> int:
    idx = int(np.searchsorted(LENGTH_EDGES, int(total_chars), side="right") - 1)
    return int(np.clip(idx, 0, len(LENGTH_EDGES) - 1))


def build_numeric_struct(text_norm: str, enc: Dict[str, object]) -> np.ndarray:
    """24 维数值结构特征（固定长度，全部裁剪到大致 0~1 或 log 尺度）。"""
    s = text_norm
    total_chars = len(s)
    ids = list(enc["head_ids"]) + list(enc["tail_ids"])
    token_count = max(len(ids), 1)
    stats = enc["stats"]
    lines = s.count("\n") + 1 if s else 0
    window_chars = int(enc["window_chars"])
    window_ratio = window_chars / max(total_chars, 1)

    digits = sum(1 for ch in s if ch.isdigit())
    cjk = sum(1 for ch in s if _is_cjk_cp(ord(ch)))
    ascii_alpha = sum(1 for ch in s if ch.isascii() and ch.isalpha())
    punct = sum(1 for ch in s if unicodedata.category(ch).startswith("P"))
    spaces = sum(1 for ch in s if ch.isspace())
    newlines = s.count("\n")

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
    assert len(feats) == NUMERIC_STRUCT_DIM, len(feats)
    return np.asarray(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# 原始数据文本抽取（与全量 v6 词表构建时一致的 10 个来源）
# ---------------------------------------------------------------------------

def text_from_content(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        for k in ("answer", "text", "content", "value"):
            if k in c and c[k] is not None:
                v = c[k]
                if isinstance(v, str):
                    return v
                if isinstance(v, (dict, list, tuple)):
                    return text_from_content(v)
        return ""
    if isinstance(c, (list, tuple)):
        parts = []
        for x in c:
            v = text_from_content(x)
            if v:
                parts.append(v)
        return "\n".join(parts)
    return ""


def last_assistant_text(conv, require_nonempty: bool = False) -> str:
    if not conv:
        return ""
    if isinstance(conv, str):
        try:
            conv = json.loads(conv)
        except Exception:
            return ""
    if not isinstance(conv, (list, tuple)):
        return ""
    for m in reversed(conv):
        if isinstance(m, dict):
            role = str(m.get("role", "")).lower()
            if role in ("assistant", "model"):
                txt = text_from_content(m.get("content") if m.get("content") is not None else m.get("text"))
                if txt.strip() or not require_nonempty:
                    return txt
    return ""


_EXPERT_PART = re.compile(r"'role': 'assistant', 'content':")
_EXPERT_TEXT = re.compile(r"'text': (\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')", re.S)


def expert_text(s: str) -> str:
    if not s:
        return ""
    parts = list(_EXPERT_PART.finditer(s))
    if not parts:
        return ""
    seg = s[parts[-1].end():]
    texts = []
    for m in _EXPERT_TEXT.finditer(seg):
        try:
            texts.append(ast.literal_eval(m.group(1)))
        except Exception:
            pass
    return "\n".join(texts)


def _label_dict(row) -> Dict[str, object]:
    return {
        "model": str(row.model),
        "params_total_b": row.params_total_b,
        "est_params_total_b": row.est_params_total_b,
        "est_confidence": row.est_confidence,
        "est_params_range": row.est_params_range,
    }


def load_label_lookups(project_dir: Path) -> Dict[str, object]:
    """返回各数据集的标签查找表（都基于项目里的 parquet/csv 标签，不重新估算）。"""
    extra_path = project_dir / "labeled_extra" / "all_extra_answer_labels.parquet"
    extra = pd.read_parquet(extra_path)
    maps: Dict[str, object] = {}

    for ds in (
        "arena-human-preference-140k",
        "arena-human-preference-100k",
        "arena-human-preference-55k",
        "lmsys-chatbot-arena-conversations",
        "arena-expert-5k",
    ):
        sub = extra[extra["dataset"] == ds]
        maps[ds] = {(str(r.raw_id), str(r.side)): _label_dict(r) for r in sub.itertuples(index=False)}

    sub = extra[extra["dataset"] == "agent-arena-alignment"]
    maps["agent-arena-alignment"] = {str(r.raw_id): _label_dict(r) for r in sub.itertuples(index=False)}

    sub = extra[extra["dataset"] == "arena-hard-auto"]
    maps["arena-hard-auto"] = {
        (str(r.raw_id), str(r.model)): _label_dict(r) for r in sub.itertuples(index=False)
    }

    for ds in (
        "details_HuggingFaceTB__SmolLM2-1.7B-Instruct",
        "details_meta-llama__Llama-3.2-1B-Instruct",
    ):
        sub = extra[extra["dataset"] == ds]
        if len(sub):
            maps[ds] = _label_dict(next(sub.itertuples(index=False)))

    sessions = pd.read_parquet(project_dir / "sessions_labels.parquet")
    maps["agent-arena-10k"] = {str(r.session_id): _label_dict(r) for r in sessions.itertuples(index=False)}
    return maps


def iter_extra_raw(project_dir: Path) -> Iterator[Tuple[str, str, str, str, str]]:
    """按 10 个来源顺序产出 (dataset, raw_id, side, model, text)。"""
    extra_dir = project_dir / "extra_datasets"

    # 1) 140k
    import pyarrow.parquet as pq

    ds = "arena-human-preference-140k"
    for f in sorted(glob.glob(str(extra_dir / ds / "data" / "*.parquet"))):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=512, columns=["id", "model_a", "model_b", "conversation_a", "conversation_b"]):
            for row in batch.to_pylist():
                rid = str(row["id"])
                yield ds, rid, "a", str(row["model_a"]), last_assistant_text(row.get("conversation_a"))
                yield ds, rid, "b", str(row["model_b"]), last_assistant_text(row.get("conversation_b"))

    # 2) 100k
    ds = "arena-human-preference-100k"
    f = str(extra_dir / ds / "data" / "arena-explorer-preference-100k.parquet")
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=512, columns=["question_id", "model_a", "model_b", "conversation_a", "conversation_b"]):
        for row in batch.to_pylist():
            rid = str(row["question_id"])
            yield ds, rid, "a", str(row["model_a"]), last_assistant_text(row.get("conversation_a"))
            yield ds, rid, "b", str(row["model_b"]), last_assistant_text(row.get("conversation_b"))

    # 3) 55k
    ds = "arena-human-preference-55k"
    f = str(extra_dir / ds / "train.csv")
    for chunk in pd.read_csv(f, usecols=["id", "model_a", "model_b", "response_a", "response_b"], chunksize=2000):
        for row in chunk.itertuples(index=False):
            rid = str(row.id)
            for side, model_name, raw in (("a", row.model_a, row.response_a), ("b", row.model_b, row.response_b)):
                try:
                    arr = json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    arr = [raw]
                txt = ""
                if isinstance(arr, list):
                    for x in reversed(arr):
                        if isinstance(x, str) and x.strip():
                            txt = x
                            break
                elif isinstance(arr, str):
                    txt = arr
                yield ds, rid, side, str(model_name), txt

    # 4) lmsys
    ds = "lmsys-chatbot-arena-conversations"
    f = glob.glob(str(extra_dir / "lmsys-chatbot_arena_conversations" / "data" / "*.parquet"))[0]
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=512, columns=["question_id", "model_a", "model_b", "conversation_a", "conversation_b"]):
        for row in batch.to_pylist():
            rid = str(row["question_id"])
            yield ds, rid, "a", str(row["model_a"]), last_assistant_text(row.get("conversation_a"))
            yield ds, rid, "b", str(row["model_b"]), last_assistant_text(row.get("conversation_b"))

    # 5) expert 5k（conversation 是 numpy 数组字符串，沿用正则抽取）
    ds = "arena-expert-5k"
    f = str(extra_dir / ds / "data" / "train-00000-of-00001.parquet")
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg, columns=["id", "model_a", "model_b", "conversation_a", "conversation_b"]).to_pylist():
            rid = str(row["id"])
            yield ds, rid, "a", str(row["model_a"]), expert_text(row.get("conversation_a"))
            yield ds, rid, "b", str(row["model_b"]), expert_text(row.get("conversation_b"))

    # 6) arena-hard-auto（每文件一个模型，jsonl）
    ds = "arena-hard-auto"
    for f in sorted(glob.glob(str(extra_dir / ds / "data" / "*" / "model_answer" / "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                yield ds, str(j.get("uid", "")), "", str(j.get("model", "")), last_assistant_text(j.get("messages") or [])

    # 7) alignment
    ds = "agent-arena-alignment"
    f = glob.glob(str(extra_dir / ds / "data" / "sessions" / "*.parquet"))[0]
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=32, columns=["session_id", "model", "messages"]):
        for row in batch.to_pylist():
            yield ds, str(row["session_id"]), "", str(row["model"]), last_assistant_text(row.get("messages"), require_nonempty=True)

    # 8) SmolLM2 details（model_response.text 列表）
    ds = "details_HuggingFaceTB__SmolLM2-1.7B-Instruct"
    for f in sorted(glob.glob(str(extra_dir / ds / "**" / "*.parquet"), recursive=True)):
        try:
            t = pq.read_table(f, columns=["model_response"])
        except Exception:
            continue
        for i, v in enumerate(t.column(0).to_pylist()):
            yield ds, f"{Path(f).stem}:{i}", "", "HuggingFaceTB/SmolLM2-1.7B-Instruct", text_from_content(v)

    # 9) Llama 1B details（gpqa predictions 字段）
    ds = "details_meta-llama__Llama-3.2-1B-Instruct"
    files = glob.glob(str(extra_dir / ds / "**" / "*.parquet"), recursive=True)
    files = [x for x in files if "gpqa" in os.path.basename(x)]
    for f in sorted(files):
        vals = pq.read_table(f, columns=["predictions"]).column(0).to_pylist()
        for i, p in enumerate(vals):
            txt = ""
            if isinstance(p, str):
                try:
                    v = ast.literal_eval(p)
                    if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and v[0]:
                        first = v[0][0]
                        if isinstance(first, list):
                            txt = "\n".join(str(x) for x in first)
                        elif isinstance(first, str):
                            txt = first
                except Exception:
                    txt = p
            else:
                txt = text_from_content(p)
            yield ds, f"gpqa_main:{i}", "", "meta-llama/Llama-3.2-1B-Instruct", txt


def iter_agent10k_raw(project_dir: Path) -> Iterator[Tuple[str, str, str, str, str]]:
    ds = "agent-arena-10k"
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(str(project_dir / "agent-arena-10k" / "data" / "sessions" / "*.parquet"))):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=32, columns=["session_id", "model", "messages"]):
            for row in batch.to_pylist():
                yield ds, str(row["session_id"]), "", str(row["model"]), last_assistant_text(row.get("messages"), require_nonempty=True)


def iter_labeled_raw(project_dir: Path):
    """流式产出全量 (dataset, raw_id, model, text, label_dict)。"""
    lookups = load_label_lookups(project_dir)
    missing = 0

    # agent-arena-10k 放在最前
    for ds, rid, side, model, text in iter_agent10k_raw(project_dir):
        lbl = lookups["agent-arena-10k"].get(rid)
        if lbl is None:
            missing += 1
            continue
        yield ds, rid, model, text, lbl

    for ds, rid, side, model, text in iter_extra_raw(project_dir):
        if ds in ("arena-human-preference-140k", "arena-human-preference-100k",
                  "arena-human-preference-55k", "lmsys-chatbot-arena-conversations", "arena-expert-5k"):
            lbl = lookups[ds].get((rid, side))
        elif ds == "agent-arena-alignment":
            lbl = lookups[ds].get(rid)
        elif ds == "arena-hard-auto":
            lbl = lookups[ds].get((rid, model))
        else:
            lbl = lookups.get(ds)
        if lbl is None:
            missing += 1
            continue
        yield ds, rid, model, text, lbl
    if missing:
        print(f"[warn] skipped {missing} rows without matched labels", file=sys.stderr)


def smoke_raw_samples(project_dir: Path, limit: int = 2):
    """只读每个数据集开头几条，用于快速自检，不扫描全量。"""
    import pyarrow.parquet as pq

    lookups = load_label_lookups(project_dir)
    extra_dir = project_dir / "extra_datasets"

    # agent-arena-10k
    f = sorted(glob.glob(str(project_dir / "agent-arena-10k" / "data" / "sessions" / "*.parquet")))[0]
    n = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=limit, columns=["session_id", "model", "messages"]):
        for row in batch.to_pylist():
            rid = str(row["session_id"])
            yield "agent-arena-10k", rid, str(row["model"]), last_assistant_text(row.get("messages"), True), lookups["agent-arena-10k"].get(rid)
            n += 1
            if n >= limit:
                break
        if n >= limit:
            break

    # 对话对战类
    def battle(ds, path, id_col, ca, cb):
        n = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=limit, columns=[id_col, "model_a", "model_b", ca, cb]):
            for row in batch.to_pylist():
                rid = str(row[id_col])
                yield ds, rid, str(row["model_a"]), last_assistant_text(row.get(ca)), lookups[ds].get((rid, "a"))
                yield ds, rid, str(row["model_b"]), last_assistant_text(row.get(cb)), lookups[ds].get((rid, "b"))
                n += 1
                if n >= limit:
                    return

    yield from battle("arena-human-preference-140k", sorted(glob.glob(str(extra_dir / "arena-human-preference-140k/data/*.parquet")))[0], "id", "conversation_a", "conversation_b")
    yield from battle("arena-human-preference-100k", str(extra_dir / "arena-human-preference-100k/data/arena-explorer-preference-100k.parquet"), "question_id", "conversation_a", "conversation_b")
    yield from battle("lmsys-chatbot-arena-conversations", glob.glob(str(extra_dir / "lmsys-chatbot_arena_conversations/data/*.parquet"))[0], "question_id", "conversation_a", "conversation_b")

    # 55k
    ds = "arena-human-preference-55k"
    df = pd.read_csv(extra_dir / ds / "train.csv", nrows=limit, usecols=["id", "model_a", "model_b", "response_a", "response_b"])
    for row in df.itertuples(index=False):
        rid = str(row.id)
        for side, model_name, raw in (("a", row.model_a, row.response_a), ("b", row.model_b, row.response_b)):
            arr = json.loads(raw) if isinstance(raw, str) else raw
            txt = ""
            if isinstance(arr, list):
                for x in reversed(arr):
                    if isinstance(x, str) and x.strip():
                        txt = x
                        break
            yield ds, rid, str(model_name), txt, lookups[ds].get((rid, side))

    # expert
    ds = "arena-expert-5k"
    f = str(extra_dir / ds / "data/train-00000-of-00001.parquet")
    pf = pq.ParquetFile(f)
    seen = 0
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg, columns=["id", "model_a", "model_b", "conversation_a", "conversation_b"]).to_pylist():
            rid = str(row["id"])
            yield ds, rid, str(row["model_a"]), expert_text(row.get("conversation_a")), lookups[ds].get((rid, "a"))
            yield ds, rid, str(row["model_b"]), expert_text(row.get("conversation_b")), lookups[ds].get((rid, "b"))
            seen += 1
            if seen >= limit:
                break
        if seen >= limit:
            break

    # hard-auto
    ds = "arena-hard-auto"
    f = sorted(glob.glob(str(extra_dir / ds / "data/*/model_answer/*.jsonl")))[0]
    seen = 0
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            j = json.loads(line)
            rid, model = str(j.get("uid", "")), str(j.get("model", ""))
            yield ds, rid, model, last_assistant_text(j.get("messages") or []), lookups[ds].get((rid, model))
            seen += 1
            if seen >= limit:
                break

    # alignment
    ds = "agent-arena-alignment"
    f = glob.glob(str(extra_dir / ds / "data/sessions/*.parquet"))[0]
    seen = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=limit, columns=["session_id", "model", "messages"]):
        for row in batch.to_pylist():
            rid = str(row["session_id"])
            yield ds, rid, str(row["model"]), last_assistant_text(row.get("messages"), True), lookups[ds].get(rid)
            seen += 1
            if seen >= limit:
                break
        if seen >= limit:
            break

    # SmolLM2 details
    ds = "details_HuggingFaceTB__SmolLM2-1.7B-Instruct"
    files = sorted(glob.glob(str(extra_dir / ds / "**/*.parquet"), recursive=True))
    for f in files:
        try:
            t = pq.read_table(f, columns=["model_response"])
        except Exception:
            continue
        for i, v in enumerate(t.column(0).to_pylist()[:limit]):
            yield ds, f"{Path(f).stem}:{i}", "HuggingFaceTB/SmolLM2-1.7B-Instruct", text_from_content(v), lookups[ds]
        break

    # Llama details
    ds = "details_meta-llama__Llama-3.2-1B-Instruct"
    files = [x for x in glob.glob(str(extra_dir / ds / "**/*.parquet"), recursive=True) if "gpqa" in os.path.basename(x)]
    f = sorted(files)[0]
    vals = pq.read_table(f, columns=["predictions"]).column(0).to_pylist()[:limit]
    for i, p in enumerate(vals):
        txt = ""
        if isinstance(p, str):
            try:
                v = ast.literal_eval(p)
                if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and v[0]:
                    first = v[0][0]
                    txt = "\n".join(str(x) for x in first) if isinstance(first, list) else (first if isinstance(first, str) else "")
            except Exception:
                txt = p
        else:
            txt = text_from_content(p)
        yield ds, f"gpqa_main:{i}", "meta-llama/Llama-3.2-1B-Instruct", txt, lookups[ds]


def prepare_cache(project_dir: Path, cache_path: Path, min_chars: int = 20):
    """把原始数据抽成缓存 parquet，只存文本+标签元数据（分词在 Dataset 里做）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    buf = []
    total = 0
    t0 = time.time()
    for ds, rid, model, text, lbl in iter_labeled_raw(project_dir):
        if len(text.strip()) < min_chars:
            continue
        try:
            targets = build_label_targets(
                lbl["params_total_b"], lbl["est_params_total_b"], lbl["est_confidence"], lbl["est_params_range"]
            )
        except Exception:
            continue
        row = {
            "dataset": ds,
            "dataset_id": DATASET_TO_ID[ds],
            "raw_id": str(rid),
            "model": str(model),
            "text": text,
            **targets,
        }
        buf.append(row)
        total += 1
        if len(buf) >= 2000:
            table = pa.Table.from_pylist(buf)
            if writer is None:
                writer = pq.ParquetWriter(str(cache_path), table.schema, compression="zstd")
            writer.write_table(table)
            buf.clear()
            print(f"[cache] {total} rows, {time.time() - t0:.1f}s", flush=True)
    if buf:
        table = pa.Table.from_pylist(buf)
        if writer is None:
            writer = pq.ParquetWriter(str(cache_path), table.schema, compression="zstd")
        writer.write_table(table)
    if writer is not None:
        writer.close()
    print(f"[cache] wrote {cache_path} rows={total} elapsed={time.time() - t0:.1f}s")


def make_sample(text: str, row: Dict[str, object], tokenizer) -> Dict[str, object]:
    enc = tokenizer.encode_window(text)
    norm = enc["text_norm"]
    fmt_id = detect_format_class(norm)
    lang_id = detect_language_class(norm)
    struct_num = build_numeric_struct(norm, enc)
    total_chars = int(enc["total_chars"])

    soft_bins = row.get("soft_bins")
    if isinstance(soft_bins, str):
        soft_bins = json.loads(soft_bins)
    if soft_bins is None or len(soft_bins) != NUM_BINS:
        soft_bins = [0.0] * NUM_BINS
        soft_bins[int(row["bin_index"])] = 1.0

    return {
        "head_ids": enc["head_ids"],
        "tail_ids": enc["tail_ids"],
        "struct_num": struct_num,
        "format_id": int(fmt_id),
        "language_id": int(lang_id),
        "length_id": length_class(total_chars),
        "dataset_id": int(row.get("dataset_id", 0)),
        "target_log10": float(row["target_log10"]),
        "soft_bins": np.asarray(soft_bins, dtype=np.float32),
        "u_low": float(row["u_low"]),
        "u_high": float(row["u_high"]),
        "weight": float(row["weight"]),
        "params_b": float(row["params_b"]),
        "confidence": str(row.get("confidence", "public")),
        "model": str(row.get("model", "")),
    }


class SizeprintDataset(Dataset):
    def __init__(self, parquet_path: str | Path, tokenizer, max_rows: Optional[int] = None):
        self.df = pd.read_parquet(parquet_path)
        if max_rows is not None:
            self.df = self.df.iloc[:max_rows].reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx].to_dict()
        return make_sample(row["text"], row, self.tokenizer)


def collate_samples(batch: List[Dict[str, object]]) -> Dict[str, object]:
    if torch is None:
        raise RuntimeError("PyTorch is required for collate_samples")
    max_h = max(len(x["head_ids"]) for x in batch)
    max_t = max(len(x["tail_ids"]) for x in batch)
    B = len(batch)
    head_ids = torch.zeros(B, max_h, dtype=torch.long)
    tail_ids = torch.zeros(B, max_t, dtype=torch.long)
    for i, x in enumerate(batch):
        h = x["head_ids"]
        t = x["tail_ids"]
        if h:
            head_ids[i, : len(h)] = torch.tensor(h, dtype=torch.long)
        if t:
            tail_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    def stack(key, dtype):
        return torch.tensor([x[key] for x in batch], dtype=dtype)

    return {
        "head_ids": head_ids,
        "tail_ids": tail_ids,
        "struct_num": torch.stack([torch.as_tensor(x["struct_num"], dtype=torch.float32) for x in batch]),
        "format_ids": stack("format_id", torch.long),
        "language_ids": stack("language_id", torch.long),
        "length_ids": stack("length_id", torch.long),
        "dataset_ids": stack("dataset_id", torch.long),
        "target_log10": stack("target_log10", torch.float32),
        "soft_bins": torch.stack([torch.as_tensor(x["soft_bins"], dtype=torch.float32) for x in batch]),
        "u_low": stack("u_low", torch.float32),
        "u_high": stack("u_high", torch.float32),
        "weights": stack("weight", torch.float32),
        "params_b": stack("params_b", torch.float32),
        "confidence": [x["confidence"] for x in batch],
        "model": [x["model"] for x in batch],
    }


def _cli():
    ap = argparse.ArgumentParser(description="SizePrint v7 数据准备 / 自检")
    ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-cache", action="store_true", help="从原始数据构建 cache/train_pairs.parquet")
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--smoke-test", action="store_true", help="只抽每数据集前几条，验证标签与分词，不写大缓存")
    args = ap.parse_args()

    pdir = Path(args.project_dir)
    tok = None
    if args.smoke_test:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tokenizer import VocabV6Tokenizer

        tok = VocabV6Tokenizer(pdir / "token_vocab_v6.json")
        counts = Counter()
        t0 = time.time()
        for ds, rid, model, text, lbl in smoke_raw_samples(pdir, limit=3):
            if lbl is None or len(text.strip()) < args.min_chars:
                print(f"[skip] {ds} raw_id={rid} label_missing_or_short len={len(text)}")
                continue
            targets = build_label_targets(
                lbl["params_total_b"], lbl["est_params_total_b"], lbl["est_confidence"], lbl["est_params_range"]
            )
            row = {"dataset_id": DATASET_TO_ID[ds], "model": model, **targets}
            sample = make_sample(text, row, tok)
            assert sample["struct_num"].shape == (24,)
            assert 0 <= sample["format_id"] < FORMAT_CLASSES
            assert 0 <= sample["language_id"] < LANGUAGE_CLASSES
            assert abs(sum(sample["soft_bins"]) - 1.0) < 1e-4
            assert abs(sample["u_low"] + sample["u_high"] - 1.0) < 1e-5
            counts[ds] += 1
        print("smoke counts:", dict(counts), "total:", sum(counts.values()), "elapsed:", round(time.time() - t0, 2))
        print("bin edges:", [round(float(x), 4) for x in BIN_EDGES_B])
        return

    if args.build_cache:
        prepare_cache(
            pdir,
            Path(__file__).resolve().parent / "cache" / "train_pairs.parquet",
            min_chars=args.min_chars,
        )
        return
    ap.print_help()


if __name__ == "__main__":
    _cli()