#!/usr/bin/env python3
"""评估 SizePrint V8：与 V7 相同口径的整体指标 + 模型宏平均 + 分数据集/档位/模型拆分。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if not hasattr(sys, "get_int_max_str_digits"):
    def _get_max_str_digits():
        return 4300
    sys.get_int_max_str_digits = _get_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model_v8 import build_model_v8_from_config  # noqa: E402
from model_v9 import build_model_v9_from_config  # noqa: E402
from model_v10 import build_model_v10_from_config  # noqa: E402
from model_v11 import build_model_v11_from_config  # noqa: E402
from model_v12 import build_model_v12_from_config  # noqa: E402
from model_v13 import build_model_v13_from_config  # noqa: E402
from model_v14 import build_model_v14_from_config  # noqa: E402
from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8  # noqa: E402
from dataset import DATASET_NAMES, BIN_EDGES_B  # noqa: E402


def basic_metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    pred_c = np.clip(pred, 1e-9, None)
    err = np.abs(np.log10(pred_c) - np.log10(true))
    factor = 10.0 ** err
    pred_log = np.log10(pred_c)
    true_log = np.log10(true)
    if np.std(pred_log) < 1e-12 or np.std(true_log) < 1e-12:
        rho = 0.0
    else:
        rho = float(pd.Series(pred_log).rank().corr(pd.Series(true_log).rank()))
    return {
        "rows": int(len(true)),
        "mae_log10": float(err.mean()),
        "median_factor_error": float(np.median(factor)),
        "mean_factor_error": float(factor.mean()),
        "p90_factor_error": float(np.percentile(factor, 90)),
        "within_1_5x": float((factor <= 1.5).mean()),
        "within_2x": float((factor <= 2.0).mean()),
        "within_5x": float((factor <= 5.0).mean()),
        "spearman_log10": rho,
        "pred_b_median": float(np.median(pred)),
        "true_b_median": float(np.median(true)),
        "true_log10_std": float(np.std(true_log)),
        "pred_log10_std": float(np.std(pred_log)),
    }


def group_breakdown(df: pd.DataFrame, col: str) -> dict:
    out = {}
    for key, g in df.groupby(col, dropna=False):
        m = basic_metrics(g["params_b"].to_numpy(), g["pred_b"].to_numpy())
        m["rows"] = int(len(g))
        out[str(key)] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints_v8_main" / "best.pt"))
    ap.add_argument("--data-dir", default=str(HERE / "cache" / "tokenized_v8"))
    ap.add_argument("--out", default=str(HERE / "checkpoints_v8_main" / "eval_val.json"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "npu"])
    ap.add_argument("--npu-id", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    ver = str(config.get("version", "v8")).lower()
    if ver == "v14":
        model = build_model_v14_from_config(config, pad_id=0)
    elif ver == "v13":
        model = build_model_v13_from_config(config, pad_id=0)
    elif ver == "v12":
        model = build_model_v12_from_config(config, pad_id=0)
    elif ver == "v11":
        model = build_model_v11_from_config(config, pad_id=0)
    elif ver == "v10":
        model = build_model_v10_from_config(config, pad_id=0)
    elif ver == "v9":
        model = build_model_v9_from_config(config, pad_id=0)
    else:
        model = build_model_v8_from_config(config, pad_id=0)
    model.load_state_dict(ckpt["model_state"])
    device = torch.device("cpu")
    if args.device != "cpu":
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.set_device(int(args.npu_id))
                device = torch.device(f"npu:{int(args.npu_id)}")
        except Exception:
            pass
    model.to(device)
    model.eval()

    data_dir = Path(args.data_dir)
    ds = TokenizedV8Dataset(data_dir)
    if args.fold is not None and (data_dir / "fold_ids.npy").exists():
        fold_ids = np.load(data_dir / "fold_ids.npy")
        val_idx = np.where(fold_ids == int(args.fold))[0]
    else:
        val_idx = np.load(data_dir / "val_idx.npy")
    train_idx = np.load(data_dir / "train_idx.npy") if (data_dir / "train_idx.npy").exists() else None

    loader = DataLoader(
        Subset(ds, val_idx.tolist()), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_tokenized_v8,
    )
    preds = []
    with torch.no_grad():
        for b in loader:
            b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            if type(model).__name__ in ("SizePrintV10", "SizePrintV11", "SizePrintV12", "SizePrintV13", "SizePrintV14"):
                out = model(b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"], b["language_ids"], b.get("family_ids"))
            else:
                out = model(b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"], b["language_ids"])
            preds.append(out["pred_b"].detach().cpu().numpy())
    pred = np.concatenate(preds).astype(np.float64)
    true = ds.params_b[val_idx].astype(np.float64)
    w = ds.weight[val_idx].astype(np.float64)
    conf = np.where(w >= 0.95, "public", np.where(w >= 0.85, "medium", "low"))
    dataset_ids = ds.dataset_ids[val_idx].astype(int)
    dataset_names = [DATASET_NAMES[i] if i < len(DATASET_NAMES) else f"dataset_{i}" for i in dataset_ids]
    models_path = data_dir / "models.txt"
    if models_path.exists():
        with open(models_path, encoding="utf-8") as f:
            all_models = [line.rstrip("\n") for line in f]
        model_names = [all_models[i] for i in val_idx.tolist()]
    else:
        model_names = [f"row_{i}" for i in val_idx.tolist()]
    bin_idx = ds.bin_index[val_idx].astype(int)

    df = pd.DataFrame({
        "row_index": val_idx,
        "model": model_names,
        "dataset": dataset_names,
        "confidence": conf,
        "weight": w,
        "bin_index": bin_idx,
        "params_b": true,
        "pred_b": pred,
    })
    df["pred_log10"] = np.log10(np.clip(df["pred_b"], 1e-9, None))
    df["true_log10"] = np.log10(df["params_b"])
    df["abs_log10_error"] = (df["pred_log10"] - df["true_log10"]).abs()
    df["factor_error"] = 10.0 ** df["abs_log10_error"]

    overall = basic_metrics(true, pred)
    per_model = []
    for name, g in df.groupby("model"):
        m = basic_metrics(g["params_b"].to_numpy(), g["pred_b"].to_numpy())
        m["model"] = name
        m["rows"] = int(len(g))
        per_model.append(m)
    macro = {
        "models": len(per_model),
        "macro_model_mae_log10": float(np.mean([m["mae_log10"] for m in per_model])),
        "macro_model_median_factor_error": float(np.mean([m["median_factor_error"] for m in per_model])),
        "macro_model_within_2x": float(np.mean([m["within_2x"] for m in per_model])),
    }

    by_confidence = group_breakdown(df, "confidence")
    by_dataset = group_breakdown(df, "dataset")
    by_bin = group_breakdown(df, "bin_index")
    public_metrics = basic_metrics(
        df.loc[df.confidence == "public", "params_b"].to_numpy(),
        df.loc[df.confidence == "public", "pred_b"].to_numpy(),
    ) if (df.confidence == "public").any() else {}

    baselines = {}
    if train_idx is not None and len(train_idx) > 0:
        train_true = ds.params_b[train_idx].astype(np.float64)
        candidates = {
            "train_mean_b": float(np.mean(train_true)),
            "train_median_b": float(np.median(train_true)),
            "train_geomean_b": float(10.0 ** np.mean(np.log10(np.clip(train_true, 1e-9, None)))),
        }
        for k, v in candidates.items():
            m = basic_metrics(true, np.full_like(true, v))
            m["constant_b"] = v
            baselines[k] = m

    metrics = {
        "checkpoint": str(args.ckpt),
        "epoch": ckpt.get("epoch", ckpt.get("best_epoch")),
        "val_rows": int(len(true)),
        "split": "stratified_by_param_bin_group_by_model",
        **overall,
        **macro,
        "public_only": public_metrics,
        "by_confidence": by_confidence,
        "by_dataset": by_dataset,
        "by_bin": by_bin,
        "by_model": {m["model"]: {k: v for k, v in m.items() if k != "model"} for m in per_model},
        "constant_baselines": baselines,
        "parameter_report": ckpt.get("parameter_report", {}),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_parquet(out.with_name("val_predictions.parquet"), index=False)
    breakdown = {
        "by_confidence": by_confidence,
        "by_dataset": by_dataset,
        "by_bin": by_bin,
        "by_model": metrics["by_model"],
        "macro": macro,
        "constant_baselines": baselines,
    }
    out.with_name("val_breakdown.json").write_text(json.dumps(breakdown, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("by_dataset", "by_model", "by_bin", "by_confidence")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()