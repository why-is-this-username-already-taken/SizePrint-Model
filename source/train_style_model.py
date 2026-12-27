#!/usr/bin/env python3
"""Train a heterogeneous full-answer stylometry model (HistGradientBoosting) and save val predictions."""
from pathlib import Path
import json
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
DATA = HERE / "cache/tokenized_v8_cap2000_mix"
FEAT = HERE / "cache/style_features_v1.npz"


def metrics(pred_log, true_log):
    e = np.abs(pred_log - true_log)
    return {
        "mae_log10": float(e.mean()),
        "median_factor_error": float(np.median(10.0 ** e)),
        "within_1_5x": float((e <= np.log10(1.5)).mean()),
        "within_2x": float((e <= np.log10(2.0)).mean()),
        "within_5x": float((e <= np.log10(5.0)).mean()),
    }


def main():
    t0 = time.time()
    z = np.load(FEAT, allow_pickle=True)
    X = z["X"]
    names = list(z["names"])
    target = np.load(DATA / "target_log10.npy").astype(np.float64)
    weight = np.load(DATA / "weight.npy").astype(np.float64)
    train_idx = np.load(DATA / "train_idx.npy")
    val_idx = np.load(DATA / "val_idx.npy")
    params_b = np.load(DATA / "params_b.npy").astype(np.float64)
    print("X", X.shape, "features", len(names), "train", len(train_idx), "val", len(val_idx), flush=True)

    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
        min_samples_leaf=60, l2_regularization=1.0,
        early_stopping=False, random_state=42,
    )
    model.fit(X[train_idx], target[train_idx], sample_weight=weight[train_idx])
    print("fit seconds", round(time.time() - t0, 1), flush=True)
    pred = model.predict(X).astype(np.float32)
    true_log = target.astype(np.float64)
    val_pred = pred[val_idx].astype(np.float64)
    val_true = true_log[val_idx]
    res = {
        "train": metrics(pred[train_idx].astype(np.float64), true_log[train_idx]),
        "val": metrics(val_pred, val_true),
        "val_ordered_by_val_idx": True,
        "feature_count": len(names),
        "features": names,
    }
    print(json.dumps({k: res[k] for k in ("train", "val")}, ensure_ascii=False, indent=2), flush=True)
    np.savez_compressed(HERE / "cache/style_model_val_preds.npz",
                        pred_all=pred, val_pred=val_pred, val_idx=val_idx)
    (HERE / "cache/style_model_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("saved", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()