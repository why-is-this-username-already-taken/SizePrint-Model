#!/usr/bin/env python3
"""导出 SizePrint V17 精准模式判卷头：未编码 float32 权重 + 固定 200 题元数据。

输出：
    grader_weights.bin        未压缩 little-endian float32，264,088 字节
    grader_meta.json          判卷配置、固定 200 题、校准系数与指标
    fixed200_frozen_ids.json  固定 200 题冻结清单与校准信息
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from grader_common import (  # noqa: E402
    build_fixed200_indices,
    fixed50_indices,
    tier_of,
)


def main():
    ap = argparse.ArgumentParser(description="Export V17 grader head as raw float32 binary")
    ap.add_argument("--head", default=str(HERE / "_runs" / "v17_grader" / "grader_head.npz"))
    ap.add_argument("--cv", default=str(HERE / "_runs" / "v17_grader" / "cv_metrics.json"))
    ap.add_argument("--subsets", default="",
                    help="optional subset_calibration.json from eval_subsets_v17.py")
    ap.add_argument("--data", default=str(HERE / "cache" / "ikp_grader_v15"))
    ap.add_argument("--ikp-root", default="/tmp/ikp_dl/ikp-main")
    ap.add_argument("--out", default=str(HERE / "_runs" / "v17_grader_bundle"))
    args = ap.parse_args()

    data = Path(args.data)
    ikp_probes = Path(args.ikp_root) / "data" / "probes" / "final_probe_set_v8.json"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(args.head)
    coef = z["coef"].astype(np.float32)
    intercept = float(z["intercept"].ravel()[0])
    mu = z["trunk_mu"].astype(np.float32)
    sd = z["trunk_sd"].astype(np.float32)
    assert coef.shape[0] == 65536 + 5 + 160, coef.shape

    cv = json.loads(Path(args.cv).read_text(encoding="utf-8"))
    questions = json.loads((data / "questions.json").read_text(encoding="utf-8"))
    models = json.loads((data / "models.json").read_text(encoding="utf-8"))
    probes = {p["id"]: p for p in json.loads(ikp_probes.read_text(encoding="utf-8"))}
    k_count = len(questions)

    fixed50 = fixed50_indices(k_count, 50)
    tier_lookup = {
        qid: str(probes[qid].get("tier") or tier_of(qid)) for qid in questions
    }
    selected, info = build_fixed200_indices(questions, tier_lookup, total=200)
    assert len(selected) == 200 and len(set(selected)) == 200
    assert set(fixed50).issubset(set(selected))

    qs = []
    for idx in selected:
        p = probes[questions[idx]]
        full_q = str(p.get("question", "")).strip()
        full_a = str(p.get("answer", "")).strip()
        qs.append({
            "id": p["id"],
            "tier": p.get("tier", ""),
            "domain": p.get("domain", ""),
            "question": full_q,
            "qTrain": full_q[:300],
            "gold": full_a[:200],
        })
    tiers = {k: int(v) for k, v in sorted(Counter(q["tier"] for q in qs).items())}

    raw = np.concatenate([
        coef,
        np.array([intercept], dtype=np.float32),
        mu,
        sd,
    ]).astype("<f4")
    assert raw.shape[0] == 65701 + 1 + 160 + 160 == 66022
    raw.tofile(out / "grader_weights.bin")

    f200 = cv["fixed200"]
    f50 = cv["fixed50"]
    metrics = {
        "graderF1": round(cv["f1"]["f1"], 4),
        "precision": round(cv["f1"]["precision"], 4),
        "recall": round(cv["f1"]["recall"], 4),
        "fixedLooW2": round(float(f200["fixedLooW2"]), 4),
        "fixedLooMedianFactor": round(float(f200["fixedLooMedianFactor"]), 3),
        "fixed50LooW2": round(float(f50["fixed50LooW2"]), 4),
        "fixed50LooMedianFactor": round(float(f50["fixed50LooMedianFactor"]), 3),
        "models": len(models),
        "questionsInPool": k_count,
        "fixedQuestions": 200,
        "selectionNote": info["selectionNote"],
    }
    calib_a = float(cv["calibA"])
    calib_b = float(cv["calibB"])
    subset_metrics = None
    if args.subsets:
        subset_data = json.loads(Path(args.subsets).read_text(encoding="utf-8"))
        subset_metrics = subset_data.get("subsetMetrics") or subset_data
    meta = {
        "nHash": 65536,
        "nOverlap": 5,
        "trunkDim": 160,
        "nCoef": 65701,
        "intercept": intercept,
        "calibA": calib_a,
        "calibB": calib_b,
        "calibNote": "log10(参数量B) ≈ calibA × 200题平均判对概率 + calibB（OOF 概率拟合）",
        "metrics": metrics,
        "tiers": tiers,
        "questions": qs,
    }
    if subset_metrics is not None:
        meta["subsetMetrics"] = subset_metrics
    (out / "grader_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    frozen = {
        "selected_ids": [q["id"] for q in qs],
        "tiers": tiers,
        "metrics": metrics,
        "calibA": calib_a,
        "calibB": calib_b,
    }
    if subset_metrics is not None:
        frozen["subsetMetrics"] = subset_metrics
    (out / "fixed200_frozen_ids.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("metrics", json.dumps(metrics, ensure_ascii=False))
    print("tiers", tiers)
    print("grader_weights.bin bytes", (out / "grader_weights.bin").stat().st_size)


if __name__ == "__main__":
    main()