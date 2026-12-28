#!/usr/bin/env python3
"""SizePrint V17 判卷流程的公共工具：固定题选择、留一校准指标与权重加载。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


SELECTION_NOTE_200 = "保留原固定50题，另按T1–T7剩余题量比例分层等距补150题"


def fixed50_indices(n_questions: int, n: int = 50) -> list[int]:
    """V15/V16 固定 50 题：在 1,311 道题池中等距取点。"""
    k = int(n_questions)
    return [int((i + 0.5) * k / n) for i in range(n)]


def largest_remainder(counts: list[int], total: int) -> list[int]:
    """按比例分配整数名额，余数按小数部分从大到小补齐；并列时按原顺序。"""
    s = int(sum(counts))
    if s <= 0:
        return [0 for _ in counts]
    base = [int(total * c // s) for c in counts]
    left = int(total) - sum(base)
    order = sorted(range(len(counts)), key=lambda i: (-(total * counts[i] % s), i))
    for i in order[:left]:
        base[i] += 1
    return base


def tier_of(question_id: str) -> str:
    """从 IKP 题目 ID 中取难度档，例如 IKP_T1_0004 -> T1。"""
    parts = str(question_id).split("_")
    return parts[1] if len(parts) > 2 and parts[1].startswith("T") else "unknown"


def build_fixed200_indices(question_ids: list[str], tier_lookup: dict[str, str] | None = None,
                           total: int = 200) -> tuple[list[int], dict]:
    """复现 V17 的固定 200 题选择，返回按题池顺序排序的索引和选择信息。

    步骤：
    1. 保留 V15 的固定 50 题；
    2. 其余 150 个名额按 T1–T7 剩余题量比例用最大余数法分配；
    3. 每个档位的剩余题池按 (i + 0.5) * n / m 等距抽取。
    """
    qids = [str(x) for x in question_ids]
    k = len(qids)
    fixed50 = fixed50_indices(k, 50)
    fixed50_set = set(fixed50)
    tier_lookup = dict(tier_lookup or {})
    tiers = sorted({tier_lookup.get(qid) or tier_of(qid) for qid in qids})
    remaining_by_tier = {
        t: [i for i, qid in enumerate(qids) if i not in fixed50_set and (tier_lookup.get(qid) or tier_of(qid)) == t]
        for t in tiers
    }
    quotas = largest_remainder([len(remaining_by_tier[t]) for t in tiers], total - len(fixed50))
    picked = []
    per_tier_new = {}
    for t, m in zip(tiers, quotas):
        rem = remaining_by_tier[t]
        per_tier_new[t] = int(m)
        if m <= 0:
            continue
        if m > len(rem):
            raise ValueError(f"tier {t} quota {m} exceeds remaining pool {len(rem)}")
        picked.extend(rem[int((i + 0.5) * len(rem) / m)] for i in range(m))
    selected = sorted(fixed50 + picked)
    if len(set(selected)) != total:
        raise ValueError(f"fixed set size mismatch: {len(set(selected))} != {total}")
    info = {
        "fixed50_indices": fixed50,
        "new_per_tier": per_tier_new,
        "selectionNote": SELECTION_NOTE_200,
    }
    return selected, info


def web_subset_indices(question_ids: list[str], n: int,
                       tier_lookup: dict[str, str] | None = None) -> list[int]:
    """复现网页端 selectProbeQuestions(n) 的分层子集选择。

    题目按 tier 首次出现顺序分组；每组名额为 n * len(group) / total，
    先取整数、余数按小数部分从大到小补齐；组内用 (j + 0.5) * len / count 等距抽取。
    """
    qids = [str(x) for x in question_ids]
    total = len(qids)
    n = int(n)
    if n <= 0:
        raise ValueError("subset size must be positive")
    if n >= total:
        return list(range(total))
    tier_lookup = dict(tier_lookup or {})
    groups: dict[str, list[int]] = {}
    for i, qid in enumerate(qids):
        tier = tier_lookup.get(qid) or tier_of(qid)
        groups.setdefault(tier, []).append(i)
    keys = list(groups.keys())
    quotas = [n * len(groups[k]) / total for k in keys]
    counts = [int(q) for q in quotas]
    left = n - sum(counts)
    order = sorted(range(len(keys)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for j in range(left):
        counts[order[j % len(order)]] += 1
    selected: list[int] = []
    for k, c in zip(keys, counts):
        group = groups[k]
        if c <= 0:
            continue
        if c >= len(group):
            selected.extend(group)
            continue
        selected.extend(group[int((j + 0.5) * len(group) / c)] for j in range(c))
    return selected


def loo_calibration_metrics(prob: np.ndarray, model_index: np.ndarray, question_index: np.ndarray,
                            logp: np.ndarray, selected: list[int]) -> dict:
    """在指定题目集合上做按模型留一校准，返回 2 倍以内命中率、中位倍数与全量拟合系数。"""
    prob = np.asarray(prob, dtype=np.float64)
    model_index = np.asarray(model_index, dtype=np.int64)
    question_index = np.asarray(question_index, dtype=np.int64)
    logp = np.asarray(logp, dtype=np.float64)
    selected = [int(x) for x in selected]
    m_count = len(logp)
    k_count = int(question_index.max()) + 1 if len(question_index) else 0
    pg = np.zeros((m_count, k_count), dtype=np.float64)
    pg[model_index, question_index] = prob
    score = pg[:, selected].mean(axis=1)
    errs = []
    for i in range(m_count):
        train = np.arange(m_count) != i
        a, b = np.polyfit(score[train], logp[train], 1)
        errs.append(abs(a * score[i] + b - logp[i]))
    errs = np.asarray(errs, dtype=np.float64)
    a, b = np.polyfit(score, logp, 1)
    return {
        "looW2": float((errs <= np.log10(2.0)).mean()),
        "looMedianFactor": float(np.median(10.0 ** errs)),
        "calibA": float(a),
        "calibB": float(b),
    }


def load_grader_weights(path: str | Path, meta: dict | None = None) -> dict:
    """读取未编码 little-endian float32 判卷头权重。"""
    raw = np.fromfile(path, dtype="<f4")
    n_hash = int((meta or {}).get("nHash", 65536))
    n_overlap = int((meta or {}).get("nOverlap", 5))
    trunk_dim = int((meta or {}).get("trunkDim", 160))
    n_coef = n_hash + n_overlap + trunk_dim
    expected = n_coef + 1 + trunk_dim + trunk_dim
    if raw.size != expected:
        raise ValueError(f"grader weights length {raw.size} != {expected}")
    coef = raw[:n_coef].astype(np.float32)
    intercept = float(raw[n_coef])
    mu = raw[n_coef + 1:n_coef + 1 + trunk_dim].astype(np.float32)
    sd = raw[n_coef + 1 + trunk_dim:].astype(np.float32)
    return {"coef": coef, "intercept": intercept, "trunk_mu": mu, "trunk_sd": sd}


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)