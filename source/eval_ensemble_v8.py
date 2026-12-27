#!/usr/bin/env python3
"""在验证集上检查 V7 / V8 预测集成的增益（按 row_index 对齐）。"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def metrics(true, pred):
    true = np.asarray(true, float)
    pred = np.clip(np.asarray(pred, float), 1e-9, None)
    err = np.abs(np.log10(pred) - np.log10(true))
    factor = 10.0 ** err
    pred_log = np.log10(pred)
    true_log = np.log10(true)
    rho = 0.0
    if np.std(pred_log) > 1e-12 and np.std(true_log) > 1e-12:
        rho = float(pd.Series(pred_log).rank().corr(pd.Series(true_log).rank()))
    return {
        "mae_log10": float(err.mean()),
        "median_factor_error": float(np.median(factor)),
        "within_2x": float((factor <= 2.0).mean()),
        "spearman": rho,
        "pred_std": float(pred_log.std()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", default=str(HERE / "checkpoints_tune_hub3" / "val_predictions.parquet"))
    ap.add_argument("--main", default=str(HERE / "val_v8_main_predictions.parquet"))
    ap.add_argument("--opt1", default=str(HERE / "val_v8_opt1_predictions.parquet"))
    ap.add_argument("--opt2", default=str(HERE / "val_v8_opt2_predictions.parquet"))
    ap.add_argument("--out", default=str(HERE / "v8_ensemble_results.json"))
    args = ap.parse_args()

    frames = {}
    for name, path in [("v7", args.v7), ("main", args.main), ("opt1", args.opt1), ("opt2", args.opt2)]:
        p = Path(path)
        if p.exists():
            d = pd.read_parquet(p, columns=["row_index", "model", "params_b", "pred_b"]).copy()
            d["pred_log"] = np.log10(np.clip(d["pred_b"].to_numpy(float), 1e-9, None))
            frames[name] = d.set_index("row_index")
    base = frames["v7"]
    aligned = {"v7": base}
    for name, d in frames.items():
        if name == "v7":
            continue
        aligned[name] = d.reindex(base.index)

    def score(pred_log):
        pred_b = 10.0 ** np.asarray(pred_log, float)
        m = metrics(base["params_b"].to_numpy(), pred_b)
        # macro per model (models in base index)
        per = []
        for _, idx in base.groupby("model").groups.items():
            g = base.loc[idx]
            per.append(metrics(g["params_b"].to_numpy(), pred_b[base.index.get_indexer(idx)])["mae_log10"])
        m["macro_mae"] = float(np.mean(per))
        return m

    results = {}
    for name in aligned:
        results[name] = score(aligned[name]["pred_log"].to_numpy())
    combos = {
        "v7+main": ["v7", "main"],
        "v7+main+opt2": ["v7", "main", "opt2"],
        "v7+main+opt1+opt2": ["v7", "main", "opt1", "opt2"],
    }
    for cname, names in combos.items():
        if all(n in aligned for n in names):
            results[cname] = score(np.mean([aligned[n]["pred_log"].to_numpy() for n in names], axis=0))
    # weighted v7/main grid
    if "main" in aligned:
        best = None
        for w in np.linspace(0.0, 1.0, 21):
            m = score(w * aligned["v7"]["pred_log"].to_numpy() + (1 - w) * aligned["main"]["pred_log"].to_numpy())
            m["w_v7"] = float(w)
            if best is None or m["mae_log10"] < best["mae_log10"]:
                best = m
        results["v7+main_best_grid"] = best

    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in results.items()}, ensure_ascii=False, indent=2))
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()