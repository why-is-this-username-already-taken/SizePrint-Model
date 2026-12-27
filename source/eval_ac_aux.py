#!/usr/bin/env python3
"""Evaluate A and C on the validation cache, save per-row log10 predictions and aux probs."""
from pathlib import Path
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8
from model_v14 import build_model_v14_from_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "cache/tokenized_v8_cap2000_mix"
CKPTS = {
    "A": HERE / "_runs/v14_alloc_r64_h208_e1/best.pt",
    "C": HERE / "_runs/v14_alloc_r56_h256_e1/best.pt",
}


def run_one(ckpt):
    torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "2")))
    dev = os.environ.get("EVAL_DEVICE", "cpu")
    device = torch.device(f"npu:{int(os.environ.get('EVAL_NPU_ID','0'))}" if dev == "npu" else "cpu")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model_v14_from_config(ck["config"], pad_id=0)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    model.eval()
    ds = TokenizedV8Dataset(DATA)
    vi = np.load(DATA / "val_idx.npy")
    loader = DataLoader(Subset(ds, vi.tolist()), batch_size=int(os.environ.get("EVAL_BATCH", "64")),
                        shuffle=False, num_workers=int(os.environ.get("EVAL_WORKERS", "0")),
                        collate_fn=collate_tokenized_v8)
    ps, fs, os_ = [], [], []
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if bi % 200 == 0:
                print(os.path.basename(str(ckpt)), "batch", bi, flush=True)
            for k, v in list(b.items()):
                if torch.is_tensor(v):
                    b[k] = v.to(device, non_blocking=False)
            out = model(b["head_ids"], b["tail_ids"], b["struct_num"],
                        b["format_ids"], b["language_ids"], b.get("family_ids"))
            ps.append(out["pred_b"].detach().cpu().float().numpy())
            fs.append(torch.softmax(out["aux_logits"]["family"], -1).detach().cpu().float().numpy())
            if "open" in out["aux_logits"]:
                os_.append(torch.softmax(out["aux_logits"]["open"], -1).detach().cpu().float().numpy())
    return (np.concatenate(ps).astype(np.float32), np.concatenate(fs).astype(np.float32),
            np.concatenate(os_).astype(np.float32), ds, vi)


def met(pred, true_log):
    err = np.abs(np.log10(np.clip(pred, 1e-9, None)) - true_log)
    return float(err.mean()), float((err <= np.log10(2.0)).mean())


def main():
    out = {}
    for name, path in CKPTS.items():
        pb, fp, op, ds, vi = run_one(path)
        out[f"pred_{name}"] = pb
        out[f"family_{name}"] = fp
        out[f"open_{name}"] = op
        out.update(true_b=ds.params_b[vi].astype(np.float32),
                   true_family=ds.family_ids[vi].astype(np.int64), val_idx=vi.astype(np.int64))
        print(name, "raw", met(pb, np.log10(ds.params_b[vi].astype(np.float64))), flush=True)
    out["pred_mean"] = np.sqrt(out["pred_A"].astype(np.float64) * out["pred_C"].astype(np.float64)).astype(np.float32)
    true_log = np.log10(out["true_b"].astype(np.float64))
    for k in ("pred_A", "pred_C", "pred_mean"):
        print(k, met(out[k], true_log), flush=True)
    np.savez(HERE / "_runs/ac_val_aux.npz", **out)
    print("saved", HERE / "_runs/ac_val_aux.npz", flush=True)


if __name__ == "__main__":
    main()