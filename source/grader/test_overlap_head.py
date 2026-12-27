#!/usr/bin/env python3
"""在 v15 冻结特征（160 维）上拼显式重叠特征（5 维，复刻线性判卷器），再训判卷头看 F1 能否拉起来。"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))
from train_grader_head import f1_metrics, param_estimate_metrics  # noqa: E402

IKP = Path("/tmp/ikp_dl/ikp-main")
EXCL = {"minimax-m1-think", "hunyuan-a13b", "hunyuan-a13b-think", "hermes-3-405b",
        "ling-2.6-flash", "deepseek-v3.1-nex-n1", "intellect-3-think", "nemotron-ultra-253b"}


def overlap_feats(gold, resp):
    g = [x for x in re.split(r'[;]', str(gold)) if x.strip()]
    rl = resp.lower()
    best_sub = 0.0
    best_j = 0.0
    rt = set(re.findall(r'[a-z0-9]+', rl))
    for alt in g:
        a = re.sub(r'[^\w\s]', ' ', alt.lower())
        at = set(a.split())
        if not at:
            continue
        if a.strip() and a.strip() in rl:
            best_sub = 1.0
        best_j = max(best_j, len(at & rt) / len(at))
    r_ref = 1.0 if any(x in rl for x in ["don't know", "do not know", "not sure", "cannot determine",
                                          "can't determine", "unsure", "unknown"]) else 0.0
    words = len(resp.split())
    return [best_sub, best_j, r_ref, min(words, 100) / 100.0,
            1.0 if re.search(r'\b(19|20)\d\d\b', resp) else 0.0]


def main():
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

    # ---- 复刻 raw 顺序：models 与题目顺序都要和 build_grader_dataset 一致 ----
    summary = json.loads((IKP / "data/results/evaluation_summary.json").read_text())
    configs = json.loads((IKP / "configs/all_models.json").read_text())["models"]
    clean_ids = sorted(json.loads((IKP / "data/probes/clean_mask.json").read_text())["clean_ids"])
    probes = {p["id"]: p for p in json.loads((IKP / "data/probes/final_probe_set_v8.json").read_text())}
    golds = [str(probes[qid].get("answer", "")).strip() for qid in clean_ids]
    resps = []
    names = []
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
        names.append(name)
        resps.append([(rmap.get(pid, {}).get("model_response") or "") for pid in clean_ids])
    M, K = len(names), len(clean_ids)
    assert M == len(models_json), (M, len(models_json))
    assert [x["name"] for x in models_json] == names, "model order mismatch"
    O = np.zeros((M * K, 5), dtype=np.float32)
    for i in range(M):
        for j in range(K):
            O[i * K + j] = overlap_feats(golds[j], resps[i][j])
    print("overlap feats done", flush=True)

    # 标准化连续特征：trunk 特征按列标准化；重叠特征乘个系数让量级上来
    mu = feats.mean(0, keepdims=True)
    sd = feats.std(0, keepdims=True) + 1e-6
    Fz = (feats - mu) / sd
    X = torch.from_numpy(np.concatenate([Fz, O * 2.0], axis=1).astype(np.float32))
    y = torch.from_numpy(correct)
    D = X.shape[1]

    for kind, hidden in (("linear", 0), ("mlp", 128)):
        prob = np.zeros(len(correct), dtype=np.float32)
        for f in range(5):
            tr = np.where(row_fold != f)[0]
            te = np.where(row_fold == f)[0]
            torch.manual_seed(f)
            if kind == "linear":
                net = nn.Linear(D, 1)
            else:
                net = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            rng = np.random.default_rng(f)
            for ep in range(25):
                perm = rng.permutation(tr)
                for s in range(0, len(perm), 2048):
                    bi = perm[s:s + 2048]
                    out = net(X[bi]).squeeze(-1) if kind == "linear" else net(X[bi]).squeeze(-1)
                    loss = F.binary_cross_entropy_with_logits(out, y[bi])
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                prob[te] = torch.sigmoid(net(X[te]).squeeze(-1)).numpy()
        gm = f1_metrics(prob, correct)
        pe = param_estimate_metrics(prob, correct, model_index, question_index, model_fold, logp,
                                    k=50, draws=200, seed=42)
        print(f"== {kind} + overlap: F1 {gm} | k50 mean_w2 {pe['mean_w2']}% median_factor {pe['median_factor']}", flush=True)
        np.save(fast_out / f"grader_prob_ov_{kind}.npy", prob)


if __name__ == "__main__":
    main()