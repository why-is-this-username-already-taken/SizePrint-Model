#!/usr/bin/env python3
"""SizePrint v7 训练脚本（已实现新结构，默认未运行训练）。

用法（先构建缓存，训练时再运行）：
  python3 dataset.py --build-cache
  python3 train.py --config config.json
只检查模型结构与 2M 参数预算：
  python3 train.py --check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (  # noqa: E402
    BIN_EDGES_B,
    DATASET_TO_ID,
    SizeprintDataset,
    collate_samples,
    get_bin_index,
)
from model import SizePrintV7, check_budget  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402
from split_v7 import make_train_val_split  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_from_config(config: dict, pad_id: int = 0) -> SizePrintV7:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    return SizePrintV7(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embedding_dim"]),
        bin_edges_b=[float(x) for x in config["bins"]["edges_b"]],
        numeric_struct_dim=int(mc["numeric_struct_dim"]),
        format_classes=int(mc["format_classes"]),
        format_emb_dim=int(mc["format_emb_dim"]),
        language_classes=int(mc["language_classes"]),
        language_emb_dim=int(mc["language_emb_dim"]),
        hidden_dim=int(mc["hidden_dim"]),
        trunk_dim=int(mc["trunk_dim"]),
        attn_hidden=int(mc["attn_hidden"]),
        dropout=float(mc["dropout"]),
        dataset_classes=int(mc["dataset_classes"]),
        length_classes=int(mc["length_classes"]),
        use_dataset_aux=bool(aux.get("dataset", True)),
        use_language_aux=bool(aux.get("language", True)),
        use_format_aux=bool(aux.get("format", True)),
        use_length_aux=bool(aux.get("length", True)),
        pad_id=pad_id,
    )


def compute_loss_and_metrics(out: Dict[str, object], batch: dict, config: dict) -> Tuple[torch.Tensor, Dict[str, float]]:
    lc = config["loss"]
    weights = batch["weights"].clamp(min=1e-6)

    # 1) 主回归：Huber(log10 预测, 真值)
    main_elem = F.smooth_l1_loss(
        out["log10_pred"], batch["target_log10"], reduction="none", beta=float(lc.get("huber_delta", 1.0))
    )

    # 2) 12 档软标签交叉熵
    log_probs = F.log_softmax(out["bin_logits"], dim=-1)
    bin_elem = -(batch["soft_bins"] * log_probs).sum(dim=-1)

    # 3) 双边距离 MSE：u_low 和 u_high(=1-u_low) 都要监督
    dist_elem = 0.5 * (
        (out["u_low"] - batch["u_low"]).pow(2) + (out["u_high"] - batch["u_high"]).pow(2)
    )
    # 4) 一致性：预测的离下界/离上界比例加起来应为 1
    cons_elem = (out["u_low"] + out["u_high"] - 1.0).pow(2)

    total_elem = (
        main_elem
        + float(lc.get("w_bin", 0.25)) * bin_elem
        + float(lc.get("w_dist", 0.25)) * dist_elem
        + float(lc.get("w_consistency", 0.05)) * cons_elem
    )

    # 5) 多任务辅助头（语言/格式/长度/数据集）
    aux_logits = out.get("aux_logits", {})
    aux_specs = (
        ("language", "language_ids", "w_language", 0.1),
        ("format", "format_ids", "w_format", 0.1),
        ("length", "length_ids", "w_length", 0.1),
        ("dataset", "dataset_ids", "w_dataset", 0.1),
    )
    aux_parts = {}
    for name, key, wkey, default_w in aux_specs:
        if name in aux_logits:
            ce = F.cross_entropy(aux_logits[name], batch[key], reduction="none")
            w = float(lc.get(wkey, default_w))
            aux_parts[name] = ce
            total_elem = total_elem + w * ce

    loss = (total_elem * weights).sum() / weights.sum()

    with torch.no_grad():
        err_log10 = (out["log10_pred"] - batch["target_log10"]).abs()
        pred_bin = out["bin_probs"].argmax(dim=-1)
        true_bin = batch["soft_bins"].argmax(dim=-1)
        u_pred = 0.5 * (out["u_low"] + (1.0 - out["u_high"]))
        metrics = {
            "loss": float(loss.detach().cpu()),
            "main_huber": float((main_elem * weights).sum().cpu() / weights.sum().cpu()),
            "bin_ce": float((bin_elem * weights).sum().cpu() / weights.sum().cpu()),
            "dist_mse": float((dist_elem * weights).sum().cpu() / weights.sum().cpu()),
            "mae_log10": float(err_log10.mean().cpu()),
            "avg_factor_error": float(torch.pow(10.0, err_log10).mean().cpu()),
            "within_2x": float((err_log10 <= math.log10(2.0)).float().mean().cpu()),
            "bin_acc": float((pred_bin == true_bin).float().mean().cpu()),
            "u_mae": float((u_pred - batch["u_low"]).abs().mean().cpu()),
        }
        for name, elem in aux_parts.items():
            metrics[f"aux_{name}_ce"] = float(elem.mean().cpu())
    return loss, metrics


def split_by_model(df: pd.DataFrame, val_ratio: float, seed: int):
    """按参数档位分层、按模型分组切分，避免验证集偏向大模型；同一模型不跨训练/验证。"""
    models = df["model"].astype(str).to_numpy()
    if "params_b" in df.columns:
        params_b = df["params_b"].astype(float).to_numpy()
    elif "params_total_b" in df.columns:
        params_b = df["params_total_b"].astype(float).to_numpy()
    else:
        params_b = np.power(10.0, df["target_log10"].astype(float).to_numpy())
    if "bin_index" in df.columns:
        bin_index = df["bin_index"].astype(int).to_numpy()
    else:
        bin_index = np.array([get_bin_index(np.log10(max(x, 1e-9))) for x in params_b], dtype=np.int64)
    _, val_mask, _, _ = make_train_val_split(
        models, bin_index, params_b, val_ratio=val_ratio, seed=seed, val_fold=None,
    )
    train_idx = np.where(~val_mask)[0].tolist()
    val_idx = np.where(val_mask)[0].tolist()
    val_models = sorted(set(models[val_mask].tolist()))
    if not train_idx or not val_idx:
        raise ValueError("分层分组切分结果为空，请检查数据")
    return train_idx, val_idx, val_models


def evaluate(model, loader, device, config) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = _batch_to_device(batch, device)
            out = model(
                batch["head_ids"],
                batch["tail_ids"],
                batch["struct_num"],
                batch["format_ids"],
                batch["language_ids"],
            )
            _, m = compute_loss_and_metrics(out, batch, config)
            bsz = batch["head_ids"].shape[0]
            n += bsz
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + v * bsz
    return {k: v / max(n, 1) for k, v in sums.items()}


def _batch_to_device(batch: dict, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def train(config: dict, cache_path: Path, ckpt_dir: Path, epochs_override=None, batch_size_override=None,
          lr_override=None, workers_override=None):
    tc = config["train"]
    epochs = int(epochs_override or tc["epochs"])
    batch_size = int(batch_size_override or tc["batch_size"])
    lr = float(lr_override or tc["lr"])
    num_workers = int(tc["num_workers"] if workers_override is None else workers_override)
    seed = int(tc["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = VocabV6Tokenizer(HERE / config["vocab_file"])
    model = build_model_from_config(config, pad_id=tokenizer.pad_id).to(device)
    check_budget(model, int(config.get("parameter_budget", 2_000_000)))
    print("parameter report:", model.parameter_report())

    df = pd.read_parquet(cache_path)
    if tc.get("split_by_model", True):
        train_idx, val_idx, val_models = split_by_model(df, float(tc["val_ratio"]), seed)
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        n_val_rows = max(1, int(len(df) * float(tc["val_ratio"])))
        val_idx, train_idx = perm[:n_val_rows].tolist(), perm[n_val_rows:].tolist()
        val_models = []
    print(f"train rows={len(train_idx)} val rows={len(val_idx)} val_models={val_models}")

    full_ds = SizeprintDataset(cache_path, tokenizer)
    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        collate_fn=collate_samples, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=collate_samples, pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tc["weight_decay"]))
    total_steps = max(1, epochs * len(train_loader))
    warmup = int(tc.get("warmup_steps", 200))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        sums: Dict[str, float] = {}
        n_seen = 0
        t0 = time.time()
        for batch in train_loader:
            step += 1
            batch = _batch_to_device(batch, device)
            out = model(
                batch["head_ids"], batch["tail_ids"], batch["struct_num"],
                batch["format_ids"], batch["language_ids"],
            )
            loss, m = compute_loss_and_metrics(out, batch, config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tc.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            optimizer.step()
            scheduler.step()
            bsz = batch["head_ids"].shape[0]
            n_seen += bsz
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + v * bsz
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss={m['loss']:.4f} mae_log10={m['mae_log10']:.4f}")
        train_metrics = {k: v / max(n_seen, 1) for k, v in sums.items()}
        val_metrics = evaluate(model, val_loader, device, config)
        print(f"epoch {epoch} done in {time.time() - t0:.1f}s train={train_metrics} val={val_metrics}")
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "config": config,
            "val_metrics": val_metrics,
            "val_models": val_models,
            "parameter_report": model.parameter_report(),
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if val_metrics["mae_log10"] < best_mae:
            best_mae = val_metrics["mae_log10"]
            torch.save(ckpt, ckpt_dir / "best.pt")
    print("training finished; best val mae_log10 =", best_mae)


def main():
    ap = argparse.ArgumentParser(description="SizePrint v7 训练入口")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--cache", default=str(HERE / "cache" / "train_pairs.parquet"))
    ap.add_argument("--ckpt-dir", default=str(HERE / "checkpoints"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="只检查模型参数预算与目标配置，不读取数据、不训练")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 校验 config 里档位边界与数据层一致
    cfg_edges = np.asarray(config["bins"]["edges_b"], dtype=np.float64)
    if len(cfg_edges) != len(BIN_EDGES_B) or not np.allclose(cfg_edges, BIN_EDGES_B, rtol=1e-6):
        raise ValueError("config.json 的 bins.edges_b 与 dataset.py 的 12 档等比边界不一致")

    if args.check:
        tokenizer = VocabV6Tokenizer(HERE / config["vocab_file"])
        model = build_model_from_config(config, pad_id=tokenizer.pad_id)
        total = check_budget(model, int(config.get("parameter_budget", 2_000_000)))
        print(json.dumps({
            "parameter_report": model.parameter_report(),
            "parameter_budget": int(config.get("parameter_budget", 2_000_000)),
            "budget_left": int(config.get("parameter_budget", 2_000_000)) - total,
            "vocab_size": tokenizer.vocab_size,
            "bins": config["bins"]["count"],
        }, ensure_ascii=False, indent=2))
        return

    cache = Path(args.cache)
    if not cache.exists():
        raise FileNotFoundError(
            f"缓存不存在：{cache}\n请先运行：python3 {HERE / 'dataset.py'} --build-cache"
        )
    train(
        config, cache, Path(args.ckpt_dir),
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
        workers_override=args.num_workers,
    )


if __name__ == "__main__":
    main()