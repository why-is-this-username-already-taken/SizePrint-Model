#!/usr/bin/env python3
"""SizePrint V11：面向 CPU 的约 3M 均衡架构实验版。

参数预算分配思路：序列上的运算尽量轻，容量放到池化后的结构编码和 MLP。
- 4 层多尺度深度可分离卷积主干（第 4 层新增）；
- 更宽的 4 头注意力池化打分器，但不对每个位置做 value 大矩阵投影；
- 结构特征编码器加宽到 68→320→320→48；
- 池化 MLP 为 3028→512→384；
- 家族/公开辅助头升级为两层小 MLP，给概率校准提供更强信号；
- 继承 V10 的 60 细档输出与校准 buffer。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v9 import MultiScaleConvBlock
from model_v10 import SizePrintV10


class FusedMultiScaleConvBlock(MultiScaleConvBlock):
    """把 3 个不同核宽的中心对齐 depthwise 卷积合并成一次 k=7 卷积再算。

    数学上与原 MultiScaleConvBlock 完全等价（含 bias、padding 与梯度），
    只是把每层 3 次 depthwise conv 调用合并成 1 次，减少 CPU 调度与内存访问。
    state_dict 键名和形状保持与原版一致，可直接加载旧权重。
    """

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (x * m).transpose(1, 2)
        w3 = self.depthwise[0].weight.squeeze(1)  # [C,3]
        w5 = self.depthwise[1].weight.squeeze(1)  # [C,5]
        w7 = self.depthwise[2].weight.squeeze(1)  # [C,7]
        w = torch.zeros(w7.shape[0], 1, 7, dtype=w7.dtype, device=w7.device)
        w[:, 0, 2:5] = w[:, 0, 2:5] + w3
        w[:, 0, 1:6] = w[:, 0, 1:6] + w5
        w[:, 0, 0:7] = w[:, 0, 0:7] + w7
        n = float(len(self.depthwise))
        w = w / n
        b = sum(conv.bias for conv in self.depthwise) / n
        acc = F.conv1d(h, w, b, padding=3, groups=x.shape[-1])
        acc = F.gelu(acc)
        y = self.pointwise(acc.transpose(1, 2)) * m
        return self.norm(x + y) * m


class AttentionPoolV2(nn.Module):
    def __init__(self, dim, hidden=64, heads=4):
        super().__init__()
        self.heads = int(heads)
        self.score = nn.Sequential(
            nn.Linear(dim, int(hidden)),
            nn.Tanh(),
            nn.Linear(int(hidden), self.heads),
        )

    def forward(self, x, mask):
        logits = self.score(x)
        logits = logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        weights = torch.softmax(logits, dim=1) * mask.unsqueeze(-1).to(x.dtype)
        out = torch.bmm(weights.transpose(1, 2), x)
        return out.reshape(x.shape[0], self.heads * x.shape[-1])


class SizePrintV11(SizePrintV10):
    def __init__(self, *args, struct_hidden_dim=320, struct_dropout=0.05,
                 family_hidden_dim=384, open_hidden_dim=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_blocks = nn.ModuleList([
            FusedMultiScaleConvBlock(self.embed_dim, kernels=self.conv_kernels)
            for _ in range(self.num_conv_blocks)
        ])
        self.attn_pool = AttentionPoolV2(
            self.embed_dim, hidden=int(kwargs.get('attn_hidden', 64)),
            heads=self.attn_heads,
        )
        self.struct_encoder = nn.Sequential(
            nn.LayerNorm(self.struct_dim),
            nn.Linear(self.struct_dim, int(struct_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(struct_dropout)),
            nn.Linear(int(struct_hidden_dim), int(struct_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(struct_dropout)),
            nn.Linear(int(struct_hidden_dim), self.struct_emb_dim),
            nn.GELU(),
        )
        if self.family_head is not None:
            self.family_head = nn.Sequential(
                nn.Linear(self.trunk_dim, int(family_hidden_dim)),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(int(family_hidden_dim), self.family_classes),
            )
        if self.open_head is not None:
            self.open_head = nn.Sequential(
                nn.Linear(self.trunk_dim, int(open_hidden_dim)),
                nn.GELU(),
                nn.Linear(int(open_hidden_dim), self.open_classes),
            )


def build_model_v11_from_config(config: dict, pad_id: int = 0) -> SizePrintV11:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    from features_v8 import NUM_FINE_BINS
    model = SizePrintV11(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embedding_dim"]),
        embed_rank=int(mc.get("embed_rank", 48)),
        num_conv_blocks=int(mc.get("num_conv_blocks", 4)),
        conv_kernels=tuple(int(x) for x in mc.get("conv_kernels", [3, 5, 7])),
        num_chunks=int(mc.get("num_chunks", 4)),
        bin_edges_b=[float(x) for x in config["bins"]["edges_b"]],
        fine_bins=int(mc.get("fine_bins", NUM_FINE_BINS)),
        numeric_struct_dim=int(mc["numeric_struct_dim"]),
        format_classes=int(mc["format_classes"]),
        format_emb_dim=int(mc["format_emb_dim"]),
        language_classes=int(mc["language_classes"]),
        language_emb_dim=int(mc["language_emb_dim"]),
        hidden_dim=int(mc["hidden_dim"]),
        trunk_dim=int(mc["trunk_dim"]),
        attn_hidden=int(mc["attn_hidden"]),
        attn_heads=int(mc.get("attn_heads", 4)),
        dropout=float(mc["dropout"]),
        dataset_classes=int(mc["dataset_classes"]),
        length_classes=int(mc["length_classes"]),
        use_dataset_aux=bool(aux.get("dataset", False)),
        use_language_aux=bool(aux.get("language", True)),
        use_format_aux=bool(aux.get("format", True)),
        use_length_aux=bool(aux.get("length", True)),
        direct_regression=bool(mc.get("direct_regression", True)),
        pad_id=pad_id,
        use_std_pool=bool(mc.get("use_std_pool", False)),
        struct_emb_dim=int(mc.get("struct_emb_dim", 48)),
        family_classes=int(mc.get("family_classes", 20)),
        use_family_aux=bool(aux.get("family", False)),
        use_family_offset=bool(mc.get("use_family_offset", True)),
        use_open_aux=bool(aux.get("open", True)),
        use_open_offset=bool(mc.get("use_open_offset", True)),
        open_classes=int(mc.get("open_classes", 2)),
        struct_hidden_dim=int(mc.get("struct_hidden_dim", 320)),
        struct_dropout=float(mc.get("struct_dropout", 0.05)),
        family_hidden_dim=int(mc.get("family_hidden_dim", 384)),
        open_hidden_dim=int(mc.get("open_hidden_dim", 64)),
    )
    cal = config.get("calibration") or {}
    if cal.get("family_shift") and model.calib_family_shift.shape[0] == len(cal["family_shift"]):
        with torch.no_grad():
            model.calib_family_shift.copy_(torch.tensor(cal["family_shift"], dtype=torch.float32))
    if cal.get("open_shift") and model.calib_open_shift.shape[0] == len(cal["open_shift"]):
        with torch.no_grad():
            model.calib_open_shift.copy_(torch.tensor(cal["open_shift"], dtype=torch.float32))
    return model


def check_budget_v11(model: nn.Module, max_params: int = 3_200_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total
