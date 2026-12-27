#!/usr/bin/env python3
"""在缓存的 v15 trunk 特征（121923×160）上试 MLP 判卷头，看非线性头能不能把 F1 拉起来。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_grader_head import f1_metrics, param_estimate_metrics  # noqa: E402

data = HERE / "cache" / "ikp_grader_v15"
out = HERE / "_runs" / "grader_v15_c_head_fast"
feats = np.load(out / "trunk_feats.npy")
correct = np.load(data / "grader_correct.npy").astype(np.float32)
model_index = np.load(data / "model_index.npy").astype(np.int64)
question_index = np.load(data / "question_index.npy").astype(np.int64)
model_fold = np.load(data / "model_fold.npy").astype(np.int64)
models = json.loads((data / "models.json").read_text())
logp = np.log10(np.array([models[i]["params_B"] for i in range(len(model_fold))], dtype=np.float64))
row_fold = model_fold[model_index]
X = torch.from_numpy(feats)
y = torch.from_numpy(correct)

hidden = int(sys.argv[1]) if len(sys.argv) > 1 else 128
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
prob = np.zeros(len(correct), dtype=np.float32)
for f in range(5):
    tr = np.where(row_fold != f)[0]
    te = np.where(row_fold == f)[0]
    torch.manual_seed(f)
    net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(f)
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for s in range(0, len(perm), 2048):
            bi = perm[s:s + 2048]
            loss = F.binary_cross_entropy_with_logits(net(X[bi]).squeeze(-1), y[bi])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        prob[te] = torch.sigmoid(net(X[te]).squeeze(-1)).numpy()
    print(f"fold{f} done", flush=True)

gm = f1_metrics(prob, correct)
print("MLP grader", gm)
res = {"grader": gm, "param_estimates": []}
for k in (10, 20, 50):
    res["param_estimates"].append(param_estimate_metrics(prob, correct, model_index, question_index, model_fold, logp, k=k, draws=200, seed=42))
print(json.dumps(res, ensure_ascii=False, indent=1))
np.save(out / f"grader_prob_mlp{hidden}.npy", prob)