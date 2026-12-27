#!/usr/bin/env python3
"""SizePrint V8 预分词缓存的 Dataset / collate。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenizedV8Dataset(Dataset):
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

        self.struct_num = np.load(self.root / "struct_num.npy")
        self.format_ids = np.load(self.root / "format_ids.npy")
        self.language_ids = np.load(self.root / "language_ids.npy")
        self.length_ids = np.load(self.root / "length_ids.npy")
        self.dataset_ids = np.load(self.root / "dataset_ids.npy")
        self.target_log10 = np.load(self.root / "target_log10.npy")
        self.fine_soft_bins = np.load(self.root / "fine_soft_bins.npy")
        self.weight = np.load(self.root / "weight.npy")
        self.params_b = np.load(self.root / "params_b.npy")
        self.bin_index = np.load(self.root / "bin_index.npy")
        fam_path = self.root / "family_ids.npy"
        self.family_ids = np.load(fam_path) if fam_path.exists() else np.zeros(self.n, dtype=np.int64)

    def __len__(self):
        return self.n

    def get_batch(self, indices):
        """一次向量化取一个 batch，避免逐样本建 12 个小 tensor 再 stack。"""
        idx = np.asarray(indices, dtype=np.int64)
        bsz = int(len(idx))
        if bsz == 0:
            raise ValueError("empty batch")
        hl = np.asarray(self.head_lengths[idx], dtype=np.int64)
        tl = np.asarray(self.tail_lengths[idx], dtype=np.int64)
        max_h = int(hl.max())
        max_t = int(tl.max())
        head = np.zeros((bsz, max_h), dtype=np.int64)
        tail = np.zeros((bsz, max_t), dtype=np.int64)
        hs_off = self.head_offsets[idx]
        ts_off = self.tail_offsets[idx]
        for i in range(bsz):
            hlen = int(hl[i])
            tlen = int(tl[i])
            if hlen:
                h0 = int(hs_off[i])
                head[i, :hlen] = self.head[h0:h0 + hlen]
            if tlen:
                t0 = int(ts_off[i])
                tail[i, :tlen] = self.tail[t0:t0 + tlen]
        return {
            "head_ids": torch.from_numpy(head),
            "tail_ids": torch.from_numpy(tail),
            "struct_num": torch.from_numpy(np.array(self.struct_num[idx], dtype=np.float32)),
            "format_ids": torch.tensor(np.asarray(self.format_ids[idx]), dtype=torch.long),
            "language_ids": torch.tensor(np.asarray(self.language_ids[idx]), dtype=torch.long),
            "length_ids": torch.tensor(np.asarray(self.length_ids[idx]), dtype=torch.long),
            "dataset_ids": torch.tensor(np.asarray(self.dataset_ids[idx]), dtype=torch.long),
            "target_log10": torch.from_numpy(np.array(self.target_log10[idx], dtype=np.float32)),
            "fine_soft_bins": torch.from_numpy(np.array(self.fine_soft_bins[idx], dtype=np.float32)),
            "weights": torch.from_numpy(np.array(self.weight[idx], dtype=np.float32)),
            "params_b": torch.from_numpy(np.array(self.params_b[idx], dtype=np.float32)),
            "bin_index": torch.tensor(np.asarray(self.bin_index[idx]), dtype=torch.long),
            "family_ids": torch.tensor(np.asarray(self.family_ids[idx]), dtype=torch.long),
        }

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
            "fine_soft_bins": torch.from_numpy(np.array(self.fine_soft_bins[idx], dtype=np.float32)),
            "weights": torch.tensor(self.weight[idx], dtype=torch.float32),
            "params_b": torch.tensor(self.params_b[idx], dtype=torch.float32),
            "bin_index": torch.tensor(self.bin_index[idx], dtype=torch.long),
            "family_ids": torch.tensor(self.family_ids[idx], dtype=torch.long),
        }


def collate_tokenized_v8(batch):
    head_ids = torch.nn.utils.rnn.pad_sequence([b["head_ids"] for b in batch], batch_first=True)
    tail_ids = torch.nn.utils.rnn.pad_sequence([b["tail_ids"] for b in batch], batch_first=True)
    out = {
        "head_ids": head_ids,
        "tail_ids": tail_ids,
        "weights": torch.stack([b["weights"] for b in batch]),
    }
    for k in (
        "struct_num", "format_ids", "language_ids", "length_ids", "dataset_ids",
        "target_log10", "fine_soft_bins", "params_b", "bin_index", "family_ids",
    ):
        out[k] = torch.stack([b[k] for b in batch])
    return out