#!/usr/bin/env python3
"""同一条回答的多个窗口视图分别推理，再平均 log10 预测；用于验证多窗口 TTA 是否有效。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_v8 import basic_metrics  # noqa: E402
from train_v8 import build_configured_model  # noqa: E402
from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8  # noqa: E402

def predict(ckpt, model, data_dir, indices, batch_size=128):
    ds = TokenizedV8Dataset(data_dir)
    val_idx = np.asarray(indices, dtype=np.int64)
    loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=batch_size, shuffle=False, collate_fn=collate_tokenized_v8)
    preds, logits = [], []
    with torch.no_grad():
        for b in loader:
            if type(model).__name__ == "SizePrintV10":
                out = model(b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"], b["language_ids"], b.get("family_ids"))
            else:
                out = model(b["head_ids"], b["tail_ids"], b["struct_num"], b["format_ids"], b["language_ids"])
            preds.append(out["pred_b"].cpu().numpy())
            logits.append(out["log10_pred"].cpu().numpy())
    return ds, val_idx, np.concatenate(preds).astype(np.float64), np.concatenate(logits).astype(np.float64)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data-a", required=True)
ap.add_argument("--data-b", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch-size", type=int, default=128)
args = ap.parse_args()
ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = build_configured_model(ckpt["config"], pad_id=0)
model.load_state_dict(ckpt["model_state"])
model.eval()
torch.set_num_threads(2)
val_idx = np.load(Path(args.data_a) / "val_idx.npy")
ds, _, p_a, l_a = predict(ckpt, model, args.data_a, val_idx, args.batch_size)
ds_b = TokenizedV8Dataset(args.data_b)
if len(ds_b) == len(val_idx):
    b_idx = np.arange(len(val_idx), dtype=np.int64)
else:
    b_idx = np.load(Path(args.data_b) / "val_idx.npy")
assert len(b_idx) == len(val_idx)
_, _, p_b, l_b = predict(ckpt, model, args.data_b, b_idx, args.batch_size)
true = ds.params_b[val_idx].astype(np.float64)
assert len(p_a) == len(p_b)
for name, pred in [("view_a", p_a), ("view_b", p_b), ("mean_2view", 10 ** ((np.log10(p_a) + np.log10(p_b)) / 2))]:
    m = basic_metrics(true, pred)
    print(name, json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in m.items()}, ensure_ascii=False), flush=True)
res = {
    "ckpt": args.ckpt, "data_a": args.data_a, "data_b": args.data_b,
    "view_a": basic_metrics(true, p_a), "view_b": basic_metrics(true, p_b),
    "mean_2view": basic_metrics(true, 10 ** ((np.log10(p_a) + np.log10(p_b)) / 2)),
}
Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
