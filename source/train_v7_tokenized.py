#!/usr/bin/env python3
"""使用预分词缓存的 SizePrint V7 训练入口（模型、损失、切分逻辑与原 train.py 一致）。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Python 3.11.0rc1 兼容（远程 NPU 环境）
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_max_str_digits():
        return 4300
    sys.get_int_max_str_digits = _get_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_max_str_digits

import torch
from torch.utils.data import DataLoader, Dataset, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenized_v7_data import TokenizedV7Dataset, collate_tokenized  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402
from train import (  # noqa: E402
    _batch_to_device,
    build_model_from_config,
    compute_loss_and_metrics,
    evaluate,
    set_seed,
)
from model import check_budget  # noqa: E402
from dataset import get_bin_index  # noqa: E402


class WeightedSubset(Dataset):
    """按全局索引取样本，并把逐行权重乘上采样倍率。"""
    def __init__(self, ds, indices, multipliers=None):
        self.ds = ds
        self.indices = np.asarray(indices, dtype=np.int64)
        self.multipliers = None if multipliers is None else np.asarray(multipliers, dtype=np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        s = self.ds[idx]
        if self.multipliers is not None:
            s["weights"] = s["weights"] * float(self.multipliers[i])
        return s


def resolve_device(name: str):
    if name == "cpu":
        return torch.device("cpu")
    if name in ("auto", "npu"):
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                return torch.device("npu")
        except Exception:
            if name == "npu":
                raise
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(config: dict, data_dir: Path, ckpt_dir: Path, epochs: int, batch_size: int,
          lr: float, num_workers: int, device_name: str = "auto", threads: int = 0, log_every: int = 200,
          npu_id: int = 0):
    tc = config["train"]
    seed = int(tc["seed"])
    set_seed(seed)
    device = resolve_device(device_name)
    if device.type == "npu":
        torch.npu.set_device(int(npu_id))
        device = torch.device(f"npu:{int(npu_id)}")
    elif device.type == "cuda":
        torch.cuda.set_device(0)
    else:
        n_threads = int(threads) if threads and threads > 0 else min(2, torch.get_num_threads())
        torch.set_num_threads(max(1, n_threads))
    print("device:", device, flush=True)

    tokenizer = VocabV6Tokenizer(HERE / config["vocab_file"])
    model = build_model_from_config(config, pad_id=tokenizer.pad_id).to(device)
    check_budget(model, int(config.get("parameter_budget", 2_000_000)))
    print("parameter report:", model.parameter_report(), flush=True)

    ds = TokenizedV7Dataset(data_dir)
    train_idx = np.load(data_dir / "train_idx.npy")
    val_idx = np.load(data_dir / "val_idx.npy")
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))

    sample_cfg = config.get("sampling", {})
    model_cap = int(sample_cfg.get("model_row_cap", 0) or 0)
    bin_pow = float(sample_cfg.get("bin_balance_power", 0.0) or 0.0)
    train_mult = None
    if model_cap > 0 or bin_pow > 0:
        train_mult = np.ones(len(train_idx), dtype=np.float64)
        if model_cap > 0:
            with open(data_dir / "models.txt", encoding="utf-8") as f:
                all_models = [line.rstrip("\n") for line in f]
            tr_models = np.array([all_models[i] for i in train_idx.tolist()])
            vals, inv, cnt = np.unique(tr_models, return_inverse=True, return_counts=True)
            cap_mult = np.minimum(1.0, float(model_cap) / cnt[inv].astype(np.float64))
            train_mult *= cap_mult
            print(f"sampling model_row_cap={model_cap}: {len(cnt)} models, "
                  f"capped {int((cnt > model_cap).sum())} models", flush=True)
        if bin_pow > 0:
            tr_bins = np.array([get_bin_index(x) for x in np.clip(ds.target_log10[train_idx].astype(np.float64), 1e-9, None)])
            n_bins = int(config["bins"]["count"])
            bc = np.bincount(tr_bins, minlength=n_bins).astype(np.float64)
            ratio = (len(train_idx) / float(n_bins)) / np.maximum(bc, 1.0)
            bin_mult = np.clip(ratio ** bin_pow, 0.5, 3.0)
            train_mult *= bin_mult[tr_bins]
            print("sampling bin multipliers:", np.round(bin_mult, 3).tolist(), flush=True)
        train_set = WeightedSubset(ds, train_idx, train_mult)
    else:
        train_set = Subset(ds, train_idx.tolist())
    print(f"train rows={len(train_idx)} val rows={len(val_idx)} val_models={stats['val_models']}", flush=True)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_tokenized,
        pin_memory=False, persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        Subset(ds, val_idx.tolist()), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_tokenized,
        pin_memory=False, persistent_workers=num_workers > 0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tc["weight_decay"]))
    total_steps = max(1, epochs * len(train_loader))
    warmup = int(tc.get("warmup_steps", 200))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math_cos(progress))

    def math_cos(p):
        import math
        return math.cos(math.pi * min(1.0, max(0.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    best_mae = float("inf")
    step = 0
    total_t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        sums = {}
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
            if step % log_every == 0:
                el = time.time() - t0
                print(
                    f"epoch {epoch} step {step} rows={n_seen} loss={m['loss']:.4f} "
                    f"mae_log10={m['mae_log10']:.4f} ({n_seen / max(el, 1e-6):.0f} rows/s)",
                    flush=True,
                )
        train_metrics = {k: v / max(n_seen, 1) for k, v in sums.items()}
        val_metrics = evaluate(model, val_loader, device, config)
        elapsed = time.time() - t0
        rec = {
            "epoch": epoch,
            "epoch_seconds": round(elapsed, 1),
            "train": train_metrics,
            "val": val_metrics,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"epoch {epoch} done in {elapsed:.1f}s train_loss={train_metrics['loss']:.4f} "
            f"train_mae={train_metrics['mae_log10']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_mae={val_metrics['mae_log10']:.4f} val_within_2x={val_metrics['within_2x']:.3f} "
            f"val_bin_acc={val_metrics['bin_acc']:.3f}",
            flush=True,
        )
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "config": config,
            "val_metrics": val_metrics,
            "val_models": stats["val_models"],
            "parameter_report": model.parameter_report(),
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if val_metrics["mae_log10"] < best_mae:
            best_mae = val_metrics["mae_log10"]
            ckpt["best_epoch"] = epoch
            torch.save(ckpt, ckpt_dir / "best.pt")
    print(f"training finished in {time.time() - total_t0:.1f}s; best val mae_log10 = {best_mae:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SizePrint v7 预分词训练入口")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--data-dir", default=str(HERE / "cache" / "tokenized_v7"))
    ap.add_argument("--ckpt-dir", default=str(HERE / "checkpoints"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "npu", "cuda"])
    ap.add_argument("--npu-id", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU 线程数；0=默认")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tc = config["train"]
    train(
        config, Path(args.data_dir), Path(args.ckpt_dir),
        epochs=int(args.epochs or tc["epochs"]),
        batch_size=int(args.batch_size or tc["batch_size"]),
        lr=float(args.lr or tc["lr"]),
        num_workers=args.num_workers,
        device_name=args.device,
        threads=args.threads,
        log_every=args.log_every,
        npu_id=args.npu_id,
    )


if __name__ == "__main__":
    main()