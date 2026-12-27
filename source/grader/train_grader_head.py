#!/usr/bin/env python3
"""在 v15（SizePrintV14 组合版）上训练/评估判卷头。

用法（远端，v15 权重所在机器）：
    # 1) 冻结主干，只训判卷头（快、完全不动原文本能力）
    python train_grader_head.py --ckpt _runs/v15_c_combo_e1/best.pt \
        --data cache/ikp_grader_v15 --out _runs/grader_v15_c_head \
        --trainable head --epochs 3 --lr 1e-3

    # 2) 全模型微调 + 混原文本语料（可选）
    python train_grader_head.py --ckpt _runs/v15_c_combo_e1/best.pt \
        --data cache/ikp_grader_v15 --out _runs/grader_v15_c_ft \
        --trainable all --epochs 2 --lr 2e-4 \
        --old-data cache/tokenized_v8_cap2000_mix --old-weight 0.3

评估：按模型 5 折（model_fold.npy 已按参数量排序取模），
  1) 判卷 precision / recall / F1（阈值 0.5）
  2) 200 次随机抽 K=50 题 → 判对概率均值 → 训练折拟合 正确率→log10 参数 直线 → 测试折 2 倍以内命中率
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from model_v14 import build_model_v14_from_config  # noqa: E402
from tokenized_v8_data import TokenizedV8Dataset  # noqa: E402


def load_v15_for_grader(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = copy.deepcopy(ck["config"])
    config.setdefault("model", {})["use_grader_head"] = True
    model = build_model_v14_from_config(config, pad_id=0)
    state = ck["model_state"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("grader_head.")]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model, config


def fwd(model, b):
    return model(
        b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"], b["language_ids"],
        b.get("family_ids"),
    )


def sigmoid_probs(model, ds, idx, batch_size=256):
    model.eval()
    out = np.zeros(len(idx), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b = ds.get_batch(idx[s:s + batch_size])
            logits = fwd(model, b)["grader_logit"]
            out[s:s + len(logits)] = torch.sigmoid(logits).cpu().numpy()
    return out


def f1_metrics(prob, y):
    pred = prob >= 0.5
    y = y.astype(bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return {
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
    }


def param_estimate_metrics(prob, correct, model_index, question_index, model_fold, logp, k=50, draws=200, seed=42):
    """按之前的统一口径：随机抽 K 道题（所有模型同一套题），判对概率均值 → 五折线性校准 → 2 倍以内命中率。"""
    rng = np.random.default_rng(seed)
    M = len(logp)
    Kq = int(question_index.max()) + 1
    pm = np.zeros((M, Kq), dtype=np.float32)
    pm[model_index, question_index] = prob
    cols = np.array([rng.choice(Kq, size=k, replace=False) for _ in range(draws)]).T  # (k, draws)
    score = np.stack([pm[:, cols[:, d]].mean(1) for d in range(draws)], axis=1)  # (M, draws)

    fold_of = np.asarray(model_fold)
    pred = np.zeros_like(score)
    for f in range(5):
        tr = fold_of != f
        te = fold_of == f
        if te.sum() == 0:
            continue
        x = score[tr]
        y = logp[tr]
        xm, ym = x.mean(0), y.mean()
        a = ((x - xm) * (y - ym)[:, None]).sum(0) / (((x - xm) ** 2).sum(0) + 1e-12)
        b = ym - a * xm
        pred[te] = a[None, :] * score[te] + b[None, :]
    err = np.abs(pred - logp[:, None])
    w2 = (err <= math.log10(2)).mean(0) * 100
    return {
        "k": k,
        "mean_w2": round(float(w2.mean()), 2),
        "p10": round(float(np.percentile(w2, 10)), 2),
        "p90": round(float(np.percentile(w2, 90)), 2),
        "median_factor": round(float(np.median(10 ** err)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="v15 checkpoint (含 config / model_state)")
    ap.add_argument("--data", default=str(HERE / "cache" / "ikp_grader_v15"))
    ap.add_argument("--out", default=str(HERE / "_runs" / "grader_v15"))
    ap.add_argument("--trainable", choices=["head", "all"], default="head")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-draw", type=int, default=50)
    ap.add_argument("--num-draws", type=int, default=200)
    ap.add_argument("--old-data", default="", help="可选：原 SizePrint 预分词缓存，混训防遗忘（仅 --trainable all 时生效）")
    ap.add_argument("--old-weight", type=float, default=0.3)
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
    params_b = np.array([json.loads(((Path(args.data) / "models.json").read_text()))[i]["params_B"]
                         for i in range(len(model_fold))], dtype=np.float64)
    logp = np.log10(params_b)
    row_fold = model_fold[model_index]  # 每行的折号
    print("data rows", ds.n, "models", len(model_fold), flush=True)

    model, config = load_v15_for_grader(Path(args.ckpt))
    n_total = sum(p.numel() for p in model.parameters())
    print("loaded ckpt total params", n_total, flush=True)

    if args.trainable == "head":
        for p in model.parameters():
            p.requires_grad = False
        model.grader_head.weight.requires_grad = True
        model.grader_head.bias.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True

    params_to_train = [p for p in model.parameters() if p.requires_grad]
    print("trainable params", sum(p.numel() for p in params_to_train), flush=True)

    old_ds = TokenizedV8Dataset(args.old_data) if (args.old_data and args.trainable == "all") else None
    if old_ds is not None:
        print("old mix data rows", old_ds.n)

    prob = np.zeros(ds.n, dtype=np.float32)

    for f in range(5):
        tr_idx = np.where(row_fold != f)[0]
        te_idx = np.where(row_fold == f)[0]
        if len(te_idx) == 0:
            continue
        # 每折重新初始化判卷头（保证测试折完全没见过）
        nn.init.normal_(model.grader_head.weight, 0, 0.01)
        nn.init.zeros_(model.grader_head.bias)
        opt = torch.optim.Adam(params_to_train, lr=args.lr)
        rng = np.random.default_rng(args.seed + f)
        model.train()
        for ep in range(args.epochs):
            perm = rng.permutation(tr_idx)
            tot, nb = 0.0, 0
            for s in range(0, len(perm), args.batch_size):
                b_idx = perm[s:s + args.batch_size]
                b = ds.get_batch(b_idx)
                y = torch.from_numpy(correct[b_idx])
                logits = fwd(model, b)["grader_logit"]
                loss = F.binary_cross_entropy_with_logits(logits, y)
                if old_ds is not None:
                    oi = rng.integers(0, old_ds.n, size=len(b_idx))
                    ob = old_ds.get_batch(oi)
                    o_out = model(ob["head_ids"], ob["tail_ids"], ob["struct_num"],
                                  ob["format_ids"], ob["language_ids"], ob.get("family_ids"))
                    loss = loss + args.old_weight * F.smooth_l1_loss(o_out["log10_pred"], ob["target_log10"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            print(f"fold{f} ep{ep} loss {tot / max(nb,1):.4f} t={time.time()-t0:.0f}s", flush=True)
        prob[te_idx] = sigmoid_probs(model, ds, te_idx, batch_size=256)

    # ---- 指标 ----
    gm = f1_metrics(prob, correct)
    res = {
        "checkpoint": str(args.ckpt),
        "trainable": args.trainable,
        "epochs": args.epochs,
        "lr": args.lr,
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