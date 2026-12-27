#!/usr/bin/env python3
"""训练 SizePrint V17 精准模式判卷头，并输出固定 200 题口径的交叉验证与校准指标。

流程：
1. 从 V17 训练 checkpoint 加载主干，冻结参数，提取 160 维 trunk 特征；
2. 把回答的 char_wb 3-5 gram 哈希特征（65,536 维）、5 维重叠特征和标准化 trunk 特征拼接；
3. 5 折按模型交叉验证得到 OOF 判对概率，计算 F1、固定 50 题与固定 200 题的留一校准指标；
4. 用全量数据重训线性判卷头，保存 grader_head.npz 供 export_grader_v17.py 导出。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from build_grader_dataset import load_ikp  # noqa: E402
from grader_common import (  # noqa: E402
    build_fixed200_indices,
    fixed50_indices,
    loo_calibration_metrics,
    tier_of,
)
from model_v14 import build_model_v14_from_config  # noqa: E402
from test_overlap_head import overlap_feats  # noqa: E402
from tokenized_v8_data import TokenizedV8Dataset  # noqa: E402
from train_grader_head import f1_metrics, param_estimate_metrics  # noqa: E402


def resolve_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    return torch.device("cpu")


def extract_trunk(ckpt: Path, data: Path, out: Path, device: torch.device,
                  batch_size: int = 256) -> np.ndarray:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model_state" not in ck or "config" not in ck:
        raise ValueError("checkpoint must contain config and model_state")
    model = build_model_v14_from_config(ck["config"], pad_id=0)
    model.load_state_dict(ck["model_state"], strict=True)
    if device.type == "npu":
        torch.npu.set_device(device)
    model.to(device).eval()
    ds = TokenizedV8Dataset(data)
    feats = np.zeros((ds.n, int(ck["config"]["model"]["trunk_dim"])), dtype=np.float32)
    cap = {}
    hook = model.fine_head.register_forward_pre_hook(
        lambda m, inp: cap.__setitem__(
            "trunk", inp[0].detach().cpu().numpy().astype(np.float32)
        )
    )
    t0 = time.time()
    try:
        with torch.no_grad():
            for s in range(0, ds.n, batch_size):
                e = min(s + batch_size, ds.n)
                b = ds.get_batch(np.arange(s, e))
                model(
                    b["head_ids"].to(device),
                    b["tail_ids"].to(device),
                    b["struct_num"].to(device),
                    b["format_ids"].to(device),
                    b["language_ids"].to(device),
                    b["family_ids"].to(device),
                )
                feats[s:e] = cap["trunk"]
                if (s // batch_size) % 50 == 0:
                    print(f"[extract] {e}/{ds.n} {time.time() - t0:.1f}s", flush=True)
    finally:
        hook.remove()
    np.save(out, feats)
    print(f"[extract] saved {feats.shape} in {time.time() - t0:.1f}s", flush=True)
    return feats


def build_hash_and_overlap(data: Path, ikp_root: Path):
    questions = json.loads((data / "questions.json").read_text(encoding="utf-8"))
    models_json = json.loads((data / "models.json").read_text(encoding="utf-8"))
    models, rows, clean_ids, probes = load_ikp(ikp_root)
    if list(clean_ids) != list(questions):
        raise ValueError("question order mismatch between data cache and IKP clean_ids")
    if len(models) != len(models_json):
        raise ValueError("model count mismatch between data cache and IKP results")
    for i, (m, mj) in enumerate(zip(models, models_json)):
        if m["name"] != mj["name"] or abs(float(m["params_B"]) - float(mj["params_B"])) > 1e-6:
            raise ValueError(f"model order mismatch at {i}: {m} vs {mj}")
    k_count = len(questions)
    golds = [str(probes[qid].get("answer", "")).strip() for qid in questions]
    flat_resp = [
        str(rows[i][j].get("model_response") or "")
        for i in range(len(models))
        for j in range(k_count)
    ]
    t0 = time.time()
    overlap = np.zeros((len(flat_resp), 5), dtype=np.float32)
    for i in range(len(models)):
        for j in range(k_count):
            overlap[i * k_count + j] = overlap_feats(golds[j], flat_resp[i * k_count + j])
    print("[feat] overlap done", round(time.time() - t0, 1), flush=True)
    vec = HashingVectorizer(
        analyzer="char_wb", n_features=2 ** 16, ngram_range=(3, 5),
        alternate_sign=False, norm="l2",
    )
    ngram = vec.transform(flat_resp)
    print("[feat] ngram", ngram.shape, round(time.time() - t0, 1), flush=True)
    return ngram, overlap, questions, models_json, probes


def main():
    ap = argparse.ArgumentParser(description="Train V17 grader head (fixed 200-question protocol)")
    ap.add_argument("--ckpt", required=True, help="V17 training checkpoint with config/model_state")
    ap.add_argument("--data", default=str(HERE / "cache" / "ikp_grader_v15"),
                    help="grader cache built by build_grader_dataset.py")
    ap.add_argument("--ikp-root", default="/tmp/ikp_dl/ikp-main",
                    help="IKP repository root (only used to read raw responses and probe metadata)")
    ap.add_argument("--out", default=str(HERE / "_runs" / "v17_grader"))
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / mps / npu:0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--k-draw", type=int, default=50)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    data = Path(args.data)
    ikp_root = Path(args.ikp_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    feats = extract_trunk(Path(args.ckpt), data, out_dir / "trunk_feats.npy", device,
                          batch_size=args.batch_size)

    ngram, overlap, questions, models_json, probes = build_hash_and_overlap(data, ikp_root)
    correct = np.load(data / "grader_correct.npy").astype(np.float32)
    model_index = np.load(data / "model_index.npy").astype(np.int64)
    question_index = np.load(data / "question_index.npy").astype(np.int64)
    model_fold = np.load(data / "model_fold.npy").astype(np.int64)
    logp = np.log10(np.array([m["params_B"] for m in models_json], dtype=np.float64))
    row_fold = model_fold[model_index]

    mu = feats.mean(0, keepdims=True).astype(np.float32)
    sd = (feats.std(0, keepdims=True) + 1e-6).astype(np.float32)
    fz = (feats - mu) / sd
    x_all = sparse.hstack([
        ngram,
        sparse.csr_matrix(overlap),
        sparse.csr_matrix(fz * 0.5),
    ]).tocsr()
    print("[feat] stacked", x_all.shape, round(time.time() - t0, 1), flush=True)

    prob = np.zeros(len(correct), dtype=np.float32)
    for fold in range(5):
        train = row_fold != fold
        test = row_fold == fold
        if not np.any(test):
            continue
        clf = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=30, tol=1e-4,
                            random_state=args.seed, class_weight="balanced")
        clf.fit(x_all[train], correct[train])
        prob[test] = clf.predict_proba(x_all[test])[:, 1]
        print(f"[cv] fold {fold} done {time.time() - t0:.1f}s", flush=True)

    gm = f1_metrics(prob, correct)
    pe = param_estimate_metrics(
        prob, correct, model_index, question_index, model_fold, logp,
        k=args.k_draw, draws=args.draws, seed=args.seed,
    )

    k_count = len(questions)
    fixed50 = fixed50_indices(k_count, 50)
    tier_lookup = {
        qid: str(probes[qid].get("tier") or tier_of(qid)) for qid in questions
    }
    fixed200, info200 = build_fixed200_indices(questions, tier_lookup, total=200)
    m200 = loo_calibration_metrics(prob, model_index, question_index, logp, fixed200)
    m50 = loo_calibration_metrics(prob, model_index, question_index, logp, fixed50)

    cv_res = {
        "f1": gm,
        "k50_draws": pe,
        "fixed200": {
            "fixedLooW2": round(m200["looW2"], 4),
            "fixedLooMedianFactor": round(m200["looMedianFactor"], 3),
        },
        "fixed50": {
            "fixed50LooW2": round(m50["looW2"], 4),
            "fixed50LooMedianFactor": round(m50["looMedianFactor"], 3),
        },
        "calibA": m200["calibA"],
        "calibB": m200["calibB"],
        "fixedQuestions": 200,
        "selectionNote": info200["selectionNote"],
        "elapsed": round(time.time() - t0, 1),
    }
    print("[cv] result", json.dumps(cv_res, ensure_ascii=False), flush=True)
    np.save(out_dir / "grader_prob_allfeats.npy", prob)
    (out_dir / "cv_metrics.json").write_text(
        json.dumps(cv_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    clf = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=30, tol=1e-4,
                        random_state=args.seed, class_weight="balanced")
    clf.fit(x_all, correct)
    coef = clf.coef_.astype(np.float32).ravel()
    np.savez(
        out_dir / "grader_head.npz",
        coef=coef,
        intercept=clf.intercept_.astype(np.float32),
        trunk_mu=mu.ravel(),
        trunk_sd=sd.ravel(),
    )
    print("[final] saved grader_head.npz", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()