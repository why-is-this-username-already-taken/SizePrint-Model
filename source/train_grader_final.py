#!/usr/bin/env python3
"""最终版判卷头：全特征拼盘（char n-gram 哈希 65536 + 5 维重叠特征 + v15 trunk 160 维）线性判卷器。

- 5 折按模型留出的指标在 test_all_feats_grader.py 已测得：F1 0.962，抽 50 题估参数 57.31%。
- 这里在全部 121,923 条上重新拟合一份最终权重并保存（供推理用）。
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from test_all_feats_grader import EXCL, IKP, overlap_feats

HERE = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    data = HERE / "cache" / "ikp_grader_v15"
    fast_out = HERE / "_runs" / "grader_v15_c_head_fast"
    out = HERE / "_runs" / "v15_c_grader_final"
    out.mkdir(parents=True, exist_ok=True)

    feats = np.load(fast_out / "trunk_feats.npy").astype(np.float32)
    correct = np.load(data / "grader_correct.npy").astype(np.float32)

    summary = json.loads((IKP / "data/results/evaluation_summary.json").read_text())
    configs = json.loads((IKP / "configs/all_models.json").read_text())["models"]
    clean_ids = sorted(json.loads((IKP / "data/probes/clean_mask.json").read_text())["clean_ids"])
    probes = {p["id"]: p for p in json.loads((IKP / "data/probes/final_probe_set_v8.json").read_text())}
    golds = [str(probes[qid].get("answer", "")).strip() for qid in clean_ids]
    resps = []
    for m in summary:
        name = m["model"]
        if name in EXCL:
            continue
        cfg = configs.get(name, {})
        pb = cfg.get("params_B") or m.get("params_B")
        mtype = cfg.get("type", m.get("type", "unknown"))
        if mtype != "open" or not pb or float(pb) <= 0:
            continue
        d = json.loads((IKP / f"data/results/{name}.json").read_text())
        rmap = {r["probe_id"]: r for r in d["results"]}
        resps.append([(rmap.get(pid, {}).get("model_response") or "") for pid in clean_ids])
    M, K = len(resps), len(clean_ids)
    assert M * K == len(correct), (M, K, len(correct))
    flat_resp = [resps[i][j] for i in range(M) for j in range(K)]
    O = np.zeros((M * K, 5), dtype=np.float32)
    for i in range(M):
        for j in range(K):
            O[i * K + j] = overlap_feats(golds[j], resps[i][j])

    vec = HashingVectorizer(analyzer="char_wb", n_features=2 ** 16, ngram_range=(3, 5),
                            alternate_sign=False, norm="l2")
    R = vec.transform(flat_resp)
    mu = feats.mean(0, keepdims=True).astype(np.float32)
    sd = (feats.std(0, keepdims=True) + 1e-6).astype(np.float32)
    Fz = (feats - mu) / sd
    X = sparse.hstack([R, sparse.csr_matrix(O), sparse.csr_matrix(Fz * 0.5)]).tocsr()
    print("X", X.shape, round(time.time() - t0, 1), flush=True)

    clf = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=30, tol=1e-4,
                        random_state=42, class_weight="balanced")
    clf.fit(X, correct)
    print("fit done", round(time.time() - t0, 1), flush=True)

    coef = clf.coef_.astype(np.float32).ravel()
    np.savez_compressed(out / "grader_head.npz",
                        coef=coef, intercept=clf.intercept_.astype(np.float32),
                        trunk_mu=mu.ravel(), trunk_sd=sd.ravel())
    meta = {
        "name": "v15_c_grader_allfeats_linear",
        "base_ckpt": "_runs/v15_c_combo_e1/best.pt",
        "base_params": 1998825,
        "grader_head_params": int(coef.size + 1),
        "total_params": int(1998825 + coef.size + 1),
        "feature_dims": {
            "char_wb_3_5_hash": 65536,
            "overlap": 5,
            "trunk": 160,
            "note": "trunk 特征先按全量均值/标准差标准化后乘 0.5"
        },
        "trainer": "SGDClassifier(loss=log_loss, alpha=2e-5, max_iter=30, class_weight=balanced, random_state=42)",
        "cv_metrics_5fold_by_model": {
            "grader_f1": 0.962, "precision": 0.9674, "recall": 0.9567,
            "k50_mean_w2": 57.31, "median_factor": 1.806,
            "note": "来自 test_all_feats_grader.py（5 折按模型留出，200 次抽 50 题）"
        },
        "trained_rows": int(X.shape[0]),
        "trained_on": "all 93 models x 1311 questions"
    }
    (out / "grader_head_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()