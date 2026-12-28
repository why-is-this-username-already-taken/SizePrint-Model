#!/usr/bin/env python3
"""计算 V17 精准模式 50 / 100 / 150 / 200 题分层子集的标定指标。

输入为 train_grader_v17.py 输出的 5 折 OOF 判卷概率与判卷缓存目录：
  python source/grader/eval_subsets_v17.py \
    --prob source/grader/_runs/v17_grader/grader_prob_allfeats.npy \
    --data source/grader/cache/ikp_grader_v15

输出两种口径：
1. 留一校准：对每个子集重新按模型留一拟合 calibA / calibB；
2. 直接沿用 200 题系数部署：使用 model/v17/grader_meta.json 中的 calibA / calibB。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from grader_common import loo_calibration_metrics, web_subset_indices  # noqa: E402


SUBSET_SIZES = (50, 100, 150, 200)


def _subset_tiers(question_ids: list[str], selected: list[int]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for idx in selected:
        tier = str(question_ids[int(idx)]).split("_")[1]
        counts[tier] = counts.get(tier, 0) + 1
    return dict(sorted(counts.items()))


def evaluate(prob: np.ndarray, model_index: np.ndarray, question_index: np.ndarray,
             logp: np.ndarray, question_ids: list[str], pool: list[int],
             calib_a: float, calib_b: float) -> dict:
    prob = np.asarray(prob, dtype=np.float64)
    model_index = np.asarray(model_index, dtype=np.int64)
    question_index = np.asarray(question_index, dtype=np.int64)
    logp = np.asarray(logp, dtype=np.float64)
    m_count = len(logp)
    k_count = len(question_ids)
    pg = np.zeros((m_count, k_count), dtype=np.float64)
    pg[model_index, question_index] = prob
    threshold = np.log10(2.0)
    out = {}
    pool_ids = [question_ids[i] for i in pool]
    for n in SUBSET_SIZES:
        selected = [pool[j] for j in web_subset_indices(pool_ids, n)]
        loo = loo_calibration_metrics(prob, model_index, question_index, logp, selected)
        score = pg[:, selected].mean(axis=1)
        errs = np.abs(calib_a * score + calib_b - logp)
        out[str(n)] = {
            "questions": int(n),
            "tierCounts": _subset_tiers(question_ids, selected),
            "looW2": round(float(loo["looW2"]), 4),
            "looMedianFactor": round(float(loo["looMedianFactor"]), 3),
            "calibA": round(float(loo["calibA"]), 4),
            "calibB": round(float(loo["calibB"]), 4),
            "deployedW2": round(float((errs <= threshold).mean()), 4),
            "deployedMedianFactor": round(float(np.median(10.0 ** errs)), 3),
            "deployedMae": round(float(errs.mean()), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate V17 web question-count subsets")
    ap.add_argument("--data", default=str(HERE / "cache" / "ikp_grader_v15"),
                    help="grader cache directory built by build_grader_dataset.py")
    ap.add_argument("--prob", default=str(HERE / "_runs" / "v17_grader" / "grader_prob_allfeats.npy"),
                    help="5-fold OOF grader probabilities saved by train_grader_v17.py")
    ap.add_argument("--meta", default=str(HERE.parent.parent / "model" / "v17" / "grader_meta.json"),
                    help="V17 grader_meta.json providing the deployed 200-question calibration")
    ap.add_argument("--out", default=str(HERE / "_runs" / "v17_grader" / "subset_calibration.json"))
    ap.add_argument("--update-meta", action="store_true",
                    help="also write subsetMetrics into model/v17/grader_meta.json and fixed200_frozen_ids.json")
    args = ap.parse_args()

    data = Path(args.data)
    question_ids = json.loads((data / "questions.json").read_text(encoding="utf-8"))
    models = json.loads((data / "models.json").read_text(encoding="utf-8"))
    prob = np.load(args.prob)
    model_index = np.load(data / "model_index.npy").astype(np.int64)
    question_index = np.load(data / "question_index.npy").astype(np.int64)
    logp = np.log10(np.array([float(m["params_B"]) for m in models], dtype=np.float64))
    meta_path = Path(args.meta)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    calib_a = float(meta["calibA"])
    calib_b = float(meta["calibB"])
    if meta.get("questions"):
        fixed_ids = [str(q["id"]) for q in meta["questions"]]
    else:
        frozen_path = meta_path.parent / "fixed200_frozen_ids.json"
        fixed_ids = json.loads(frozen_path.read_text(encoding="utf-8"))["selected_ids"]
    id_to_index = {str(qid): i for i, qid in enumerate(question_ids)}
    missing = [qid for qid in fixed_ids if qid not in id_to_index]
    if missing:
        raise ValueError(f"fixed questions missing from cache: {missing[:5]}")
    pool = [id_to_index[qid] for qid in fixed_ids]

    if prob.size != len(model_index) or model_index.shape != question_index.shape:
        raise ValueError("probabilities and cache indices do not have the same shape")
    if int(model_index.max()) + 1 != len(models) or int(question_index.max()) + 1 != len(question_ids):
        raise ValueError("cache indices do not match models.json / questions.json")

    subsets = evaluate(prob, model_index, question_index, logp, question_ids, pool, calib_a, calib_b)
    result = {
        "protocol": {
            "models": len(models),
            "questionsInPool": len(question_ids),
            "fixedPoolSize": len(pool),
            "calibration": "50/100/150/200 are tier-stratified subsets of the fixed 200 questions",
            "deploymentCalib": {"calibA": calib_a, "calibB": calib_b},
        },
        "subsetMetrics": subsets,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))

    if args.update_meta:
        meta["subsetMetrics"] = subsets
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        frozen_path = meta_path.parent / "fixed200_frozen_ids.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen["subsetMetrics"] = subsets
        frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()