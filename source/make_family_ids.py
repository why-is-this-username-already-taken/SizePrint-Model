#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from family_map import family_id, FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("cache_dir")
args = ap.parse_args()
root = Path(args.cache_dir)
models = [x.rstrip("\n") for x in (root / "models.txt").open(encoding="utf-8")]
ids = np.array([family_id(m) for m in models], dtype=np.int64)
np.save(root / "family_ids.npy", ids)
counts = np.bincount(ids, minlength=len(FAMILIES))
print("wrote", root / "family_ids.npy", "rows", len(ids))
print({n: int(c) for n, c in zip(FAMILIES, counts) if c})
