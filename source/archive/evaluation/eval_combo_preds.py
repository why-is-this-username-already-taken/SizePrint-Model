#!/usr/bin/env python3
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8
from model_v14 import build_model_v14_from_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "cache/tokenized_v8_cap2000_mix"
CKPTS = {
    "A": HERE / "_runs/v15_a_combo_e1/best.pt",
    "C": HERE / "_runs/v15_c_combo_e1/best.pt",
}

def run_one(ckpt):
    device = torch.device(f"npu:{int(os.environ.get('EVAL_NPU_ID','0'))}")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model_v14_from_config(ck["config"], pad_id=0)
    model.load_state_dict(ck["model_state"])
    model.to(device); model.eval()
    ds = TokenizedV8Dataset(DATA)
    vi = np.load(DATA / "val_idx.npy")
    loader = DataLoader(Subset(ds, vi.tolist()), batch_size=128, shuffle=False,
                        num_workers=4, collate_fn=collate_tokenized_v8)
    outd = {"pred": [], "reg": [], "expect": []}
    with torch.no_grad():
        for bi, b in enumerate(loader):
            for k, v in list(b.items()):
                if torch.is_tensor(v):
                    b[k] = v.to(device)
            out = model(b["head_ids"], b["tail_ids"], b["struct_num"],
                        b["format_ids"], b["language_ids"], b.get("family_ids"))
            outd["pred"].append(out["pred_b"].detach().cpu().float().numpy())
            outd["reg"].append(out["log10_reg"].detach().cpu().float().numpy())
            outd["expect"].append(out["log10_expect"].detach().cpu().float().numpy())
            if bi % 200 == 0:
                print(os.path.basename(str(ckpt)), bi, flush=True)
    return {k: np.concatenate(v).astype(np.float32) for k, v in outd.items()}, ds, vi

def main():
    out = {}
    for name, path in CKPTS.items():
        d, ds, vi = run_one(path)
        for k, v in d.items():
            out[f"{k}_{name}"] = v
        out.update(true_b=ds.params_b[vi].astype(np.float32), val_idx=vi.astype(np.int64))
        print(name, "raw", np.abs(np.log10(out[f"pred_{name}"].astype(float)) - np.log10(ds.params_b[vi].astype(float))).mean(), flush=True)
    np.savez_compressed(HERE / "_runs/combo_val_preds.npz", **out)
    print("saved", HERE / "_runs/combo_val_preds.npz", flush=True)

if __name__ == "__main__":
    main()
