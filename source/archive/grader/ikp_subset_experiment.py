#!/usr/bin/env python3
"""用 IKP 官方公开的逐题判定结果，模拟“一次复制 K 道事实题”的实际表现。

只使用 IKP 论文 93 个已知参数量开源模型在 1,311 道清洗题上的真实 CORRECT/WRONG/REFUSAL 记录：
- 每次随机抽一个固定子集 S（按 T1–T7 分层配额，模拟网页固定发一套题）；
- 所有模型都按这一套题计算 λ=0 正确率（答对=1，其余=0）；
- 严格按留一模型 CV（与 IKP 论文口径一致）或按厂商留出 CV 拟合直线并反推参数量；
- 重复抽多套题，报告均值以及不同抽题运气下的区间（P10–P90），避免只挑一套好运气的题。
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# 与官方 scripts/loo_cv_analysis.py 一致的排除名单
EXCLUDE = {
    "minimax-m1-think", "hunyuan-a13b", "hunyuan-a13b-think", "hermes-3-405b",
    "ling-2.6-flash", "deepseek-v3.1-nex-n1", "intellect-3-think",
    "nemotron-ultra-253b",
}
LOG10_2 = math.log10(2.0)


def load_cohort(ikp_root: Path):
    summary = json.loads((ikp_root / "data/results/evaluation_summary.json").read_text())
    configs = json.loads((ikp_root / "configs/all_models.json").read_text())["models"]
    clean_ids = sorted(json.loads((ikp_root / "data/probes/clean_mask.json").read_text())["clean_ids"])
    probes_list = json.loads((ikp_root / "data/probes/final_probe_set_v8.json").read_text())
    probes = {p["id"]: p for p in probes_list}

    models, rows = [], []
    for m in summary:
        name = m["model"]
        if name in EXCLUDE:
            continue
        cfg = configs.get(name, {})
        mtype = cfg.get("type", m.get("type", "unknown"))
        pb = cfg.get("params_B") or m.get("params_B")
        if mtype == "open" and pb and float(pb) > 0:
            d = json.loads((ikp_root / f"data/results/{name}.json").read_text())
            res = {r["probe_id"]: r for r in d["results"]}
            rows.append([1.0 if res[pid].get("verdict") == "CORRECT" else 0.0 for pid in clean_ids])
            models.append({
                "name": name,
                "params_B": float(pb),
                "vendor": cfg.get("vendor") or m.get("vendor") or "unknown",
                "family": cfg.get("family") or m.get("family") or "unknown",
            })
    X = np.asarray(rows, dtype=np.float64)
    return models, X, clean_ids, probes


def loo_predict_draws(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """scores: (M, R) 每个抽题子集 R 下各模型的正确率；y: (M,) log10 参数量。

    返回留一 CV 预测，采用与 IKP 官方一致的方向：acc = a*log10(P) + b 后反解。
    """
    m, r = scores.shape
    # 在 log10(P) 轴上求 acc 的线性回归 a*lp+b 的留一版本：
    # 直接对 (lp -> acc) 用求和公式，再对每个样本反解。
    lp = y[:, None]
    n = m - 1
    sx_lp = lp.sum(axis=0, keepdims=True) - lp  # (M,1)
    s_acc = scores.sum(axis=0, keepdims=True) - scores  # (M,R)
    s_lp2 = (lp ** 2).sum(axis=0, keepdims=True) - lp ** 2
    s_lp_acc = (lp * scores).sum(axis=0, keepdims=True) - lp * scores
    denom = n * s_lp2 - sx_lp ** 2
    a = (n * s_lp_acc - sx_lp * s_acc) / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
    b = (s_acc - a * sx_lp) / n
    a_safe = np.where(np.abs(a) > 1e-6, a, 1e-6)
    return (scores - b) / a_safe


def group_predict_draws(scores: np.ndarray, y: np.ndarray, groups: list[str]) -> np.ndarray:
    m, r = scores.shape
    pred = np.zeros_like(scores)
    for g in sorted(set(groups)):
        va = np.array([x == g for x in groups])
        tr = ~va
        ytr = y[tr][:, None]
        xtr = scores[tr]
        n = int(tr.sum())
        sx = xtr.sum(axis=0, keepdims=True)
        sy = ytr.sum(axis=0, keepdims=True)
        sxx = (xtr ** 2).sum(axis=0, keepdims=True)
        sxy = (xtr * ytr).sum(axis=0, keepdims=True)
        denom = n * sxx - sx ** 2
        slope = (n * sxy - sx * sy) / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        inter = (sy - slope * sx) / n
        pred[va] = slope * scores[va] + inter
    return pred


def rule_grade_correct(resp: str, gold: str) -> bool:
    """无需裁判模型的轻量本地判卷：别名/分号分隔候选 + 年份数字精确匹配 + 词组匹配。"""
    if not resp or not resp.strip():
        return False

    def norm_tokens(s):
        s = re.sub(r"[^\w\s]", " ", s.lower().replace("’", "'"))
        return [t for t in s.split() if t not in ("the", "a", "an", "of")]

    rtoks = norm_tokens(resp)
    for alt in [g.strip() for g in str(gold).split(";") if g.strip()]:
        gt = norm_tokens(alt)
        if not gt:
            continue
        if len(gt) == 1 and re.fullmatch(r"\d+(\.\d+)?", gt[0]):
            raw_n = " ".join(rtoks)
            if re.search(r"(?<!\d)" + re.escape(gt[0]) + r"(?!\d)", raw_n):
                return True
            continue
        L = len(gt)
        if L == 1 and len(gt[0]) <= 2:
            continue
        for i in range(len(rtoks) - L + 1):
            if rtoks[i:i + L] == gt:
                return True
    return False


def make_subset_indices(k: int, tiers: list[str], tier_cols: dict[str, list[int]], rng) -> np.ndarray:
    base, rem = divmod(k, len(tiers))
    counts = [base + (1 if i < rem else 0) for i in range(len(tiers))]
    cols = []
    for t, c in zip(tiers, counts):
        cols.extend(rng.choice(tier_cols[t], size=min(c, len(tier_cols[t])), replace=False).tolist())
    if len(cols) < k:
        extra = rng.choice([c for t in tiers for c in tier_cols[t] if c not in set(cols)],
                           size=k - len(cols), replace=False).tolist()
        cols.extend(extra)
    return np.array(sorted(cols[:k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ikp-root", default="/tmp/ikp_repo/ikp-main")
    ap.add_argument("--out", default="")
    ap.add_argument("--draws", type=int, default=400)
    args = ap.parse_args()
    root = Path(args.ikp_root)
    models, X, clean_ids, probes = load_cohort(root)
    y = np.log10(np.array([m["params_B"] for m in models]))
    tiers = sorted({p["tier"] for p in probes.values()})
    tier_cols = {t: [i for i, pid in enumerate(clean_ids) if probes[pid]["tier"] == t] for t in tiers}

    rng = np.random.default_rng(20261226)
    ks = [14, 21, 35, 50, 70, 100, 140, 210, 350, 700, len(clean_ids)]
    results = []
    saved_subsets = {}

    for k in ks:
        nd = 1 if k == len(clean_ids) else min(args.draws, max(60, args.draws * (200 // max(k, 20)) if k > 200 else args.draws))
        subsets = [make_subset_indices(k, tiers, tier_cols, rng) for _ in range(nd)]
        M = np.zeros((X.shape[1], nd))
        for j, idx in enumerate(subsets):
            M[idx, j] = 1.0 / len(idx)
        scores = X @ M  # (n_models, n_draws)

        # 1) 与论文一致：留一模型 CV
        loo_pred_lp = loo_predict_draws(scores, y)
        loo_err = np.abs(loo_pred_lp - y[:, None])
        loo_w2 = (loo_err <= LOG10_2).mean(axis=0) * 100
        loo_med = np.median(10 ** loo_err, axis=0)
        loo_mae = loo_err.mean(axis=0)

        # 2) 更严格：整个厂商留出（模拟完全没见过的新厂商）
        ven_pred_lp = group_predict_draws(scores, y, [m["vendor"] for m in models])
        ven_err = np.abs(ven_pred_lp - y[:, None])
        ven_w2 = (ven_err <= LOG10_2).mean(axis=0) * 100

        # 3) 固定一套题后直接上线拟合的斜率解释度 R²（衡量这套题区分度）
        xm = scores.mean(axis=0, keepdims=True)
        ym = y.mean()
        cov = ((scores - xm) * (y[:, None] - ym)).mean(axis=0)
        r2 = cov ** 2 / np.where(scores.var(axis=0) * y.var() > 1e-15, scores.var(axis=0) * y.var(), 1e-15)

        row = {
            "k": k,
            "n_random_sets": nd,
            "loo_within_2x_mean": float(loo_w2.mean()),
            "loo_within_2x_p10": float(np.percentile(loo_w2, 10)),
            "loo_within_2x_p90": float(np.percentile(loo_w2, 90)),
            "loo_within_2x_max": float(loo_w2.max()),
            "loo_median_factor_median": float(np.median(loo_med)),
            "loo_mae_log10_mean": float(loo_mae.mean()),
            "vendor_holdout_within_2x_mean": float(ven_w2.mean()),
            "r2_median": float(np.median(r2)),
        }
        results.append(row)
        if k in (35, 50, 70, 100):
            # 保存区分度 R² 中位数附近的一套代表题，避免只挑成绩最好的题集
            med_target = np.median(r2)
            best_j = int(np.argmin(np.abs(r2 - med_target)))
            saved_subsets[f"k{k}"] = [clean_ids[i] for i in subsets[best_j]]

    # 本地规则判卷对照：检验不接裁判大模型时，纯字符串匹配判卷会把指标拉低多少
    G_rows, official_rows, texts_by_model = [], [], []
    for m in models:
        d = json.loads((root / f"data/results/{m['name']}.json").read_text())
        rmap = {r["probe_id"]: r for r in d["results"]}
        golds = [probes[pid]["answer"] for pid in clean_ids]
        texts = [rmap[pid].get("model_response") or "" for pid in clean_ids]
        G_rows.append([1.0 if rule_grade_correct(t, g) else 0.0 for t, g in zip(texts, golds)])
        official_rows.append([1.0 if rmap[pid].get("verdict") == "CORRECT" else 0.0 for pid in clean_ids])
    G = np.asarray(G_rows)
    off = np.asarray(official_rows)
    tp, fp, fn = int(((G == 1) & (off == 1)).sum()), int(((G == 1) & (off == 0)).sum()), int(((G == 0) & (off == 1)).sum())
    tcols = {t: [j for j, pid in enumerate(clean_ids) if probes[pid]["tier"] == t] for t in tiers}
    grader_subsets = []
    rng_g = np.random.default_rng(20261226)
    for k in (35, 50, 100):
        w2s = []
        for _ in range(args.draws):
            idx = make_subset_indices(k, tiers, tcols, rng_g)
            e = np.abs(loo_predict_draws(G[:, idx].mean(1)[:, None], y) - y[:, None])
            w2s.append(float((e <= LOG10_2).mean() * 100))
        grader_subsets.append({
            "k": k,
            "rule_graded_within_2x_mean": float(np.mean(w2s)),
            "rule_graded_p10": float(np.percentile(w2s, 10)),
            "rule_graded_p90": float(np.percentile(w2s, 90)),
        })

    summary = {
        "protocol": {
            "source": "IKP GitHub 19PINE-AI/ikp 官方逐题判定结果与 1,311 道清洗题",
            "n_open_models": len(models),
            "scoring": "λ=0：verdict=CORRECT 记 1，其余记 0；按固定题集算平均正确率",
            "cv": "loo_cv 与 IKP 论文一致（留一模型，但同厂商/同系列其他模型仍在训练集）；vendor_holdout 为整厂商留出（更严格）",
            "caveat": "来自官方逐题独立提问的真实回答记录；改成 50 题拼在一条消息里提问可能有上下文串扰，尚未实测。",
        },
        "full_1311_reference": results[-1],
        "by_k": results,
        "local_rule_grader": {
            "precision_vs_judge": tp / max(1, tp + fp),
            "recall_vs_judge": tp / max(1, tp + fn),
            "agreement_vs_judge": float((G == off).mean()),
            "subset_results": grader_subsets,
        },
        "representative_median_r2_subset_ids": saved_subsets,
    }
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "_runs/ikp_subset_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # 额外导出中位代表套题的完整题目+标准答案，便于网页原型直接使用
    pack_k = 50
    pack_ids = saved_subsets[f"k{pack_k}"]
    pack = [
        {"id": p["id"], "tier": p["tier"], "question": p["question"], "answer": p["answer"]}
        for p in (probes[pid] for pid in pack_ids)
    ]
    pack_path = out.parent / "ikp_sample_pack_50.json"
    pack_path.write_text(json.dumps({
        "note": "IKP 题目为英文，建议用英文提示语让对方用英文短语作答，方便本地规则匹配标准答案。",
        "prompt_prefix": "Answer the following questions in the same numbered format (1. ... 2. ...). Write ONLY the answer (a name, noun, or short phrase), with no explanation. If you don't know, write 'I don't know'.\n",
        "questions": pack,
        "full_prompt": "Answer the following questions in the same numbered format (1. ... 2. ...). Write ONLY the answer (a name, noun, or short phrase), with no explanation. If you don't know, write 'I don't know'.\n"
        + "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(pack)),
    }, ensure_ascii=False, indent=2))

    print(json.dumps({"protocol": summary["protocol"], "by_k": results}, ensure_ascii=False, indent=2))
    print("saved:", out, pack_path)


if __name__ == "__main__":
    main()