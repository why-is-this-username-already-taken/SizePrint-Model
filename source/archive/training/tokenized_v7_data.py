#!/usr/bin/env python3
"""V7 预分词缓存的 Dataset / collate：结构与 dataset.py 的 SizeprintDataset 输出完全一致。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenizedV7Dataset(Dataset):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.head = np.memmap(self.root / "head_ids.bin", dtype=np.uint16, mode="r")
        self.tail = np.memmap(self.root / "tail_ids.bin", dtype=np.uint16, mode="r")
        self.head_lengths = np.load(self.root / "head_lengths.npy")
        self.tail_lengths = np.load(self.root / "tail_lengths.npy")
        self.head_offsets = np.zeros(len(self.head_lengths) + 1, dtype=np.int64)
        np.cumsum(self.head_lengths, out=self.head_offsets[1:])
        self.tail_offsets = np.zeros(len(self.tail_lengths) + 1, dtype=np.int64)
        np.cumsum(self.tail_lengths, out=self.tail_offsets[1:])
        self.n = len(self.head_lengths)

        # 小数组一次性读进内存（约 120MB），token 序列保持 memmap
        self.struct_num = np.load(self.root / "struct_num.npy")
        self.format_ids = np.load(self.root / "format_ids.npy")
        self.language_ids = np.load(self.root / "language_ids.npy")
        self.length_ids = np.load(self.root / "length_ids.npy")
        self.dataset_ids = np.load(self.root / "dataset_ids.npy")
        self.target_log10 = np.load(self.root / "target_log10.npy")
        self.soft_bins = np.load(self.root / "soft_bins.npy")
        self.u_low = np.load(self.root / "u_low.npy")
        self.u_high = np.load(self.root / "u_high.npy")
        self.weight = np.load(self.root / "weight.npy")
        self.params_b = np.load(self.root / "params_b.npy")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        hs, he = int(self.head_offsets[idx]), int(self.head_offsets[idx + 1])
        ts, te = int(self.tail_offsets[idx]), int(self.tail_offsets[idx + 1])
        return {
            "head_ids": torch.from_numpy(np.asarray(self.head[hs:he], dtype=np.int64)),
            "tail_ids": torch.from_numpy(np.asarray(self.tail[ts:te], dtype=np.int64)),
            "struct_num": torch.from_numpy(np.array(self.struct_num[idx], dtype=np.float32)),
            "format_ids": torch.tensor(self.format_ids[idx], dtype=torch.long),
            "language_ids": torch.tensor(self.language_ids[idx], dtype=torch.long),
            "length_ids": torch.tensor(self.length_ids[idx], dtype=torch.long),
            "dataset_ids": torch.tensor(self.dataset_ids[idx], dtype=torch.long),
            "target_log10": torch.tensor(self.target_log10[idx], dtype=torch.float32),
            "soft_bins": torch.from_numpy(np.array(self.soft_bins[idx], dtype=np.float32)),
            "u_low": torch.tensor(self.u_low[idx], dtype=torch.float32),
            "u_high": torch.tensor(self.u_high[idx], dtype=torch.float32),
            "weights": torch.tensor(self.weight[idx], dtype=torch.float32),
            "params_b": torch.tensor(self.params_b[idx], dtype=torch.float32),
        }


def collate_tokenized(batch):
    head_ids = torch.nn.utils.rnn.pad_sequence([b["head_ids"] for b in batch], batch_first=True)
    tail_ids = torch.nn.utils.rnn.pad_sequence([b["tail_ids"] for b in batch], batch_first=True)
    out = {
        "head_ids": head_ids,
        "tail_ids": tail_ids,
        "weights": torch.stack([b["weights"] for b in batch]),
    }
    for k in (
        "struct_num", "format_ids", "language_ids", "length_ids", "dataset_ids",
        "target_log10", "soft_bins", "u_low", "u_high", "params_b",
    ):
        out[k] = torch.stack([b[k] for b in batch])
    return out