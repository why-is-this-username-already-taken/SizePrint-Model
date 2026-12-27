#!/usr/bin/env python3
"""全特征拼盘测试：char n-gram 哈希(65536) + 5 维重叠特征 + v15 trunk 160 维 → 线性判卷器。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_grader_head import f1_metrics, param_estimate_metrics  # noqa: E402
from test_overlap_head import overlap_feats  # noqa: E402

IKP = Path("/tmp/ikp_dl/ikp-main")
EXCL = {"minimax-m1-think", "hunyuan-a13b", "hunyuan-a13b-think", "hermes-3-405b",
        "ling-2.6-flash", "deepseek-v3.1-nex-n1", "intellect-3-think", "nemotron-ultra-253b"}


def main():
    t0 = time.time()
    data = HERE / "cache" / "ikp_grader_v15"
    fast_out = HERE / "_runs" / "grader_v15_c_head_fast"
    feats = np.load(fast_out / "trunk_feats.npy").astype(np.float32)
    correct = np.load(data / "grader_correct.npy").astype(np.float32)
    model_index = np.load(data / "model_index.npy").astype(np.int64)
    question_index = np.load(data / "question_index.npy").astype(np.int64)
    model_fold = np.load(data / "model_fold.npy").astype(np.int64)
    models_json = json.loads((data / "models.json").read_text())
    logp = np.log10(np.array([m["params_B"] for m in models_json], dtype=np.float64))
    row_fold = model_fold[model_index]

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
    flat_resp = [resps[i][j] for i in range(M) for j in range(K)]
    O = np.zeros((M * K, 5), dtype=np.float32)
    for i in range(M):
        for j in range(K):
            O[i * K + j] = overlap_feats(golds[j], resps[i][j])
    print("overlap done", round(time.time() - t0, 1), flush=True)

    vec = HashingVectorizer(analyzer="char_wb", n_features=2 ** 16, ngram_range=(3, 5),
                            alternate_sign=False, norm="l2")
    R = vec.transform(flat_resp)
    print("ngram done", R.shape, round(time.time() - t0, 1), flush=True)

    mu = feats.mean(0, keepdims=True)
    sd = feats.std(0, keepdims=True) + 1e-6
    Fz = (feats - mu) / sd
    T = sparse.csr_matrix(Fz * 0.5)
    X = sparse.hstack([R, sparse.csr_matrix(O), T]).tocsr()
    print("stacked", X.shape, round(time.time() - t0, 1), flush=True)

    prob = np.zeros(len(correct), dtype=np.float32)
    for f in range(5):
        tr = row_fold != f
        te = row_fold == f
        clf = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=30, tol=1e-4,
                            random_state=42, class_weight="balanced")
        clf.fit(X[tr], correct[tr])
        prob[te] = clf.predict_proba(X[te])[:, 1]
        print("fold", f, "done", round(time.time() - t0, 1), flush=True)

    gm = f1_metrics(prob, correct)
    pe = param_estimate_metrics(prob, correct, model_index, question_index, model_fold, logp,
                                k=50, draws=200, seed=42)
    print("== all-feats grader F1", gm, "| k50 mean_w2", pe["mean_w2"], "median_factor", pe["median_factor"], flush=True)
    np.save(fast_out / "grader_prob_allfeats.npy", prob)


if __name__ == "__main__":
    main()