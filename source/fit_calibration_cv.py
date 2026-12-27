#!/usr/bin/env python3
"""对 SizePrint 验证集辅助概率做家族/公开偏移校准，并按模型分组做 4 折 CV。"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def metrics(pred_log, true_log):
    err = np.abs(pred_log - true_log)
    return float(err.mean()), float((err <= np.log10(2.0)).mean())


def fit_shift(X, y, w, l2=1e-3):
    sw = np.sqrt(w)[:, None]
    Xw = X * sw
    yw = y * sw[:, 0]
    A = Xw.T @ Xw + l2 * np.eye(X.shape[1])
    b = Xw.T @ yw
    return np.linalg.solve(A, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", required=True)
    ap.add_argument("--data-dir", default=str(HERE / "cache/tokenized_v8_cap2000_mix"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--models-json", default=None,
                    help="可选：包含 family_names / open_names 的 JSON，用于输出命名")
    args = ap.parse_args()

    z = np.load(args.aux)
    base = np.log10(np.clip(z["pred_b"].astype(np.float64), 1e-9, None))
    true = np.log10(np.clip(z["true_b"].astype(np.float64), 1e-9, None))
    fp = z["family_probs"].astype(np.float64)
    op = z["open_probs"].astype(np.float64)
    # 去掉每组的最后一个基准列，避免两组概率各自求和为 1 造成严格共线。
    X = np.concatenate([np.ones((len(base), 1)), fp[:, :-1], op[:, :-1]], axis=1)
    y = true - base
    val_idx = z["val_idx"].astype(np.int64)
    weight = np.load(Path(args.data_dir) / "weight.npy")[val_idx].astype(np.float64)
    models_path = Path(args.data_dir) / "models.txt"
    all_models = models_path.read_text(encoding="utf-8").splitlines() if models_path.exists() else []
    names = np.array([all_models[i] if i < len(all_models) else str(i) for i in val_idx])

    mae0, w20 = metrics(base, true)
    coef_all = fit_shift(X, y, weight, args.l2)
    mae_fit, w2_fit = metrics(base + X @ coef_all, true)

    uniq = sorted(set(names.tolist()))
    fold_of = {name: i % 4 for i, name in enumerate(uniq)}
    folds = np.asarray([fold_of[n] for n in names], dtype=np.int64)
    cv_pred = np.zeros_like(base)
    for f in range(4):
        tr = folds != f
        va = folds == f
        c = fit_shift(X[tr], y[tr], weight[tr], args.l2)
        cv_pred[va] = base[va] + X[va] @ c
    mae_cv, w2_cv = metrics(cv_pred, true)

    fam_n = fp.shape[1]
    open_n = op.shape[1]
    # 把截距摊到所有家族偏移上：sum fp = 1，因此等价于全局加性偏移。
    fam_shift = np.zeros(fam_n)
    fam_shift[:fam_n - 1] = coef_all[1:fam_n]
    fam_shift += coef_all[0]
    open_shift = np.zeros(open_n)
    open_shift[:open_n - 1] = coef_all[fam_n:]
    names_map = {}
    if args.models_json and Path(args.models_json).exists():
        names_map = json.loads(Path(args.models_json).read_text(encoding="utf-8"))
    result = {
        "raw_mae_log10": mae0, "raw_within_2x": w20,
        "fit_mae_log10": mae_fit, "fit_within_2x": w2_fit,
        "cv_mae_log10": mae_cv, "cv_within_2x": w2_cv,
        "cv_folds": 4, "group": "model", "l2": args.l2,
        "family_shift": fam_shift.tolist(),
        "open_shift": open_shift.tolist(),
        "family_names": names_map.get("family_names", [str(i) for i in range(fam_n)]),
        "open_names": names_map.get("open_names", ["closed", "public"]),
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("family_shift", "open_shift")},
                     ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()