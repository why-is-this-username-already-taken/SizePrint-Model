#!/usr/bin/env python3
"""判卷头训练·加速版：冻结主干 → 先把 trunk 特征算一遍存下来 → 只在特征上训练线性判卷头。

和 train_grader_head.py --trainable head 的数学结构一致（主干冻结，只有 161 个判卷头参数在学），
区别是主干前向只算 1 次（eval 模式、无 dropout 噪声），5 折 × 多 epoch 都是毫秒级。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenized_v8_data import TokenizedV8Dataset  # noqa: E402
from train_grader_head import load_v15_for_grader, f1_metrics, param_estimate_metrics  # noqa: E402


def extract_trunk_features(model, ds, batch_size=512):
    """冻结主干，一次前向把 trunk 特征抽出来（用 fine_head 的 pre-hook 抓 trunk 输入）。"""
    n = ds.n
    cap = {}
    hook = model.fine_head.register_forward_pre_hook(lambda m, inp: cap.__setitem__("trunk", inp[0].detach()))
    model.eval()
    feats = None
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            b = ds.get_batch(np.arange(s, e))
            model(b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"],
                  b["language_ids"], b.get("family_ids"))
            tr = cap["trunk"].cpu().numpy().astype(np.float32)
            if feats is None:
                feats = np.zeros((n, tr.shape[1]), dtype=np.float32)
            feats[s:e] = tr
    hook.remove()
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(HERE / "cache" / "ikp_grader_v15"))
    ap.add_argument("--out", default=str(HERE / "_runs" / "grader_v15_c_head_fast"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-draws", type=int, default=200)
    ap.add_argument("--feat-cache", default="", help="可选：直接读已算好的 trunk 特征 .npy")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = TokenizedV8Dataset(args.data)
    correct = np.load(Path(args.data) / "grader_correct.npy").astype(np.float32)
    model_index = np.load(Path(args.data) / "model_index.npy").astype(np.int64)
    question_index = np.load(Path(args.data) / "question_index.npy").astype(np.int64)
    model_fold = np.load(Path(args.data) / "model_fold.npy").astype(np.int64)
    models = json.loads((Path(args.data) / "models.json").read_text())
    params_b = np.array([models[i]["params_B"] for i in range(len(model_fold))], dtype=np.float64)
    logp = np.log10(params_b)
    row_fold = model_fold[model_index]

    model, config = load_v15_for_grader(Path(args.ckpt))
    n_total = sum(p.numel() for p in model.parameters())
    trunk_dim = model.grader_head.in_features
    print(f"data rows {ds.n} models {len(model_fold)} | total params {n_total} | trunk_dim {trunk_dim}", flush=True)

    feat_path = Path(args.feat_cache) if args.feat_cache else (out / "trunk_feats.npy")
    if args.feat_cache and feat_path.exists():
        feats = np.load(feat_path).astype(np.float32)
        print(f"loaded cached features {feats.shape} from {feat_path} t={time.time()-t0:.0f}s", flush=True)
    else:
        feats = extract_trunk_features(model, ds)
        np.save(feat_path, feats)
        print(f"extracted trunk features {feats.shape} t={time.time()-t0:.0f}s", flush=True)

    feats_t = torch.from_numpy(feats)
    prob = np.zeros(ds.n, dtype=np.float32)

    for f in range(5):
        tr_idx = np.where(row_fold != f)[0]
        te_idx = np.where(row_fold == f)[0]
        if len(te_idx) == 0:
            continue
        torch.manual_seed(args.seed + f)
        w = torch.zeros(trunk_dim, dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=args.lr)
        rng = np.random.default_rng(args.seed + f)
        x_tr = feats_t[tr_idx]
        y_tr = torch.from_numpy(correct[tr_idx])
        n_tr = len(tr_idx)
        for ep in range(args.epochs):
            perm = torch.from_numpy(rng.permutation(n_tr))
            tot, nb = 0.0, 0
            for s in range(0, n_tr, args.batch_size):
                bi = perm[s:s + args.batch_size]
                logits = x_tr[bi] @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_tr[bi])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            if ep == 0 or (ep + 1) % 10 == 0 or ep == args.epochs - 1:
                print(f"fold{f} ep{ep} loss {tot / max(nb, 1):.4f} t={time.time()-t0:.0f}s", flush=True)
        with torch.no_grad():
            prob[te_idx] = torch.sigmoid(feats_t[te_idx] @ w + b).numpy()
        print(f"fold{f} done t={time.time()-t0:.0f}s", flush=True)

    gm = f1_metrics(prob, correct)
    res = {
        "checkpoint": str(args.ckpt),
        "trainable": "head_cache",
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grader": gm,
        "param_estimates": [],
    }
    n_questions = int(question_index.max()) + 1
    for k in (1, 10, 20, 50):
        if k > n_questions:
            continue
        res["param_estimates"].append(param_estimate_metrics(
            prob, correct, model_index, question_index, model_fold, logp,
            k=k, draws=args.num_draws, seed=42))
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    np.save(out / "grader_prob.npy", prob)
    print("saved", out, f"elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()