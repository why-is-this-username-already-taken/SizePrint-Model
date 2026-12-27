#!/usr/bin/env python3
"""SizePrint V13：在 V12 基础上继续压缩池化 MLP，把省下的参数分给上下文分支。

- 通过配置把 hidden_dim 从 256 裁到 224（暖启动时保留前 224 个隐藏单元）；
- 追加一个 dilation=2 的深度可分离残差卷积块，零初始化，扩大感受野；
- 增加头尾交互特征（乘积 + 绝对差）的低维残差分支；
- 增加结构特征对 trunk 的轻量门控（scale/shift，零初始化）。
所有新分支初始输出为 0，不改变已有检查点的初始行为。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v9 import pool_segment
from model_v12 import SizePrintV12


class DilatedResidualBlock(nn.Module):
    def __init__(self, dim, kernel=5, dilation=2):
        super().__init__()
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size=kernel, padding=(kernel // 2) * dilation,
            dilation=dilation, groups=dim, bias=True,
        )
        self.pointwise = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.pointwise.weight)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (x * m).transpose(1, 2)
        h = F.gelu(self.depthwise(h))
        y = self.pointwise(h.transpose(1, 2)) * m
        return (x + y) * m


class SizePrintV13(SizePrintV12):
    def __init__(self, *args, dilated_blocks: int = 1, dilation: int = 2,
                 use_cross_branch: bool = True, cross_dim: int = 32,
                 use_struct_gate: bool = True, struct_gate_dim: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        for _ in range(max(0, int(dilated_blocks))):
            self.conv_blocks.append(DilatedResidualBlock(self.embed_dim, kernel=5, dilation=int(dilation)))

        self.use_cross_branch = bool(use_cross_branch)
        self.cross_dim = int(cross_dim)
        if self.use_cross_branch:
            cross_in_dim = 4 * self.embed_dim
            self.cross_proj = nn.Sequential(
                nn.LayerNorm(cross_in_dim),
                nn.Linear(cross_in_dim, self.cross_dim),
                nn.GELU(),
            )
            self.cross_out = nn.Linear(self.cross_dim, self.trunk_dim)
            nn.init.zeros_(self.cross_out.weight)
            nn.init.zeros_(self.cross_out.bias)
        else:
            self.cross_proj = None
            self.cross_out = None

        self.use_struct_gate = bool(use_struct_gate)
        self.struct_gate_dim = int(struct_gate_dim)
        if self.use_struct_gate:
            self.struct_gate = nn.Sequential(
                nn.LayerNorm(self.struct_dim),
                nn.Linear(self.struct_dim, self.struct_gate_dim),
                nn.GELU(),
                nn.Linear(self.struct_gate_dim, 2 * self.trunk_dim),
            )
            nn.init.zeros_(self.struct_gate[-1].weight)
            nn.init.zeros_(self.struct_gate[-1].bias)
        else:
            self.struct_gate = None

    def forward(self, head_ids, tail_ids, struct_num, format_ids, language_ids, family_ids=None):
        fmt = self.format_emb(format_ids)
        lang = self.language_emb(language_ids)
        struct_raw = torch.cat([struct_num, fmt, lang], dim=-1)
        head_pool, head_layers = self._encode_segment_with_layers(head_ids)
        tail_pool, tail_layers = self._encode_segment_with_layers(tail_ids)
        struct_feat = self.struct_encoder(struct_raw)
        pooled = torch.cat([head_pool, tail_pool, struct_raw, struct_feat], dim=-1)
        trunk = self.mlp(pooled)

        if self.layer_fuse_proj is not None and self.layer_fuse_out is not None:
            h = self.layer_fuse_proj(head_layers)
            t = self.layer_fuse_proj(tail_layers)
            trunk = trunk + self.layer_fuse_out(torch.cat([h, t], dim=-1))
        if self.cross_proj is not None and self.cross_out is not None:
            hc = head_pool[:, :2 * self.embed_dim]
            tc = tail_pool[:, :2 * self.embed_dim]
            cross_in = torch.cat([hc * tc, (hc - tc).abs()], dim=-1)
            trunk = trunk + self.cross_out(self.cross_proj(cross_in))
        if self.struct_gate is not None:
            gate = self.struct_gate(struct_raw)
            scale, shift = gate.chunk(2, dim=-1)
            trunk = trunk * (1.0 + scale) + shift

        fine_logits = self.fine_head(trunk)
        fine_probs = torch.softmax(fine_logits, dim=-1)
        base_log10 = (fine_probs * self.fine_log_centers).sum(dim=-1)
        offset = 0.5 * self.fine_log_width * torch.tanh(self.offset_head(trunk).squeeze(-1))
        log10_expect = base_log10 + offset
        log10_reg = self.reg_head(trunk).squeeze(-1)
        family_logits = self.family_head(trunk) if self.family_head is not None else None
        open_logits = self.open_head(trunk) if self.open_head is not None else None
        log10_pred = log10_reg if self.direct_regression else log10_expect
        if self.use_family_offset and family_logits is not None:
            family_probs = torch.softmax(family_logits, dim=-1)
            log10_pred = log10_pred + (family_probs * self.family_offset).sum(dim=-1)
        if self.open_offset is not None and open_logits is not None:
            open_probs = torch.softmax(open_logits, dim=-1)
            log10_pred = log10_pred + (open_probs * self.open_offset).sum(dim=-1)
        if self.family_moe is not None and family_logits is not None:
            gate_f = torch.softmax(family_logits, dim=-1).detach()
            expert_values = self.family_moe(trunk)
            log10_pred = log10_pred + (gate_f * expert_values).sum(dim=-1)
        if self.open_expert is not None and open_logits is not None:
            gate_o = torch.softmax(open_logits, dim=-1).detach()
            log10_pred = log10_pred + (gate_o * self.open_expert(trunk)).sum(dim=-1)
        if family_logits is not None:
            family_probs = torch.softmax(family_logits, dim=-1)
            log10_pred = log10_pred + (family_probs * self.calib_family_shift).sum(dim=-1)
        if open_logits is not None:
            open_probs = torch.softmax(open_logits, dim=-1)
            log10_pred = log10_pred + (open_probs * self.calib_open_shift).sum(dim=-1)
        pred_b = torch.pow(10.0, log10_pred)
        coarse_probs = fine_probs.view(-1, self.n_bins, self.fine_per_coarse).sum(dim=-1)

        out = {
            "fine_logits": fine_logits,
            "fine_probs": fine_probs,
            "bin_probs": coarse_probs,
            "log10_pred": log10_pred,
            "log10_expect": log10_expect,
            "log10_reg": log10_reg,
            "pred_b": pred_b,
            "offset": offset,
        }
        aux_logits = {}
        if self.dataset_head is not None:
            aux_logits["dataset"] = self.dataset_head(trunk)
        if self.language_head is not None:
            aux_logits["language"] = self.language_head(trunk)
        if self.format_head is not None:
            aux_logits["format"] = self.format_head(trunk)
        if self.length_head is not None:
            aux_logits["length"] = self.length_head(trunk)
        if family_logits is not None:
            aux_logits["family"] = family_logits
        if open_logits is not None:
            aux_logits["open"] = open_logits
        out["aux_logits"] = aux_logits
        return out

    def parameter_report(self):
        parts = super().parameter_report()
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0
        dilated = sum(
            p.numel() for i, b in enumerate(self.conv_blocks) if i >= 3 for p in b.parameters()
        )
        parts["conv_blocks"] = max(0, parts.get("conv_blocks", 0) - dilated)
        parts["dilated_conv"] = dilated
        parts["cross_branch"] = n(self.cross_proj) + n(self.cross_out)
        parts["struct_gate"] = n(self.struct_gate)
        parts["total"] = sum(v for k, v in parts.items() if k != "total")
        return parts


def build_model_v13_from_config(config: dict, pad_id: int = 0) -> SizePrintV13:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    from features_v8 import NUM_FINE_BINS

    model = SizePrintV13(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embedding_dim"]),
        embed_rank=int(mc.get("embed_rank", 48)),
        num_conv_blocks=int(mc.get("num_conv_blocks", 3)),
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
        num_fusion_layers=int(mc.get("num_fusion_layers", 3)),
        layer_fuse_dim=int(mc.get("layer_fuse_dim", 32)),
        family_moe_hidden=int(mc.get("family_moe_hidden", 24)),
        use_family_moe=bool(mc.get("use_family_moe", True)),
        use_open_expert=bool(mc.get("use_open_expert", True)),
        dilated_blocks=int(mc.get("dilated_blocks", 1)),
        dilation=int(mc.get("dilation", 2)),
        use_cross_branch=bool(mc.get("use_cross_branch", True)),
        cross_dim=int(mc.get("cross_dim", 32)),
        use_struct_gate=bool(mc.get("use_struct_gate", True)),
        struct_gate_dim=int(mc.get("struct_gate_dim", 32)),
    )
    cal = config.get("calibration") or {}
    if cal.get("family_shift") and model.calib_family_shift.shape[0] == len(cal["family_shift"]):
        with torch.no_grad():
            model.calib_family_shift.copy_(torch.tensor(cal["family_shift"], dtype=torch.float32))
    if cal.get("open_shift") and model.calib_open_shift.shape[0] == len(cal["open_shift"]):
        with torch.no_grad():
            model.calib_open_shift.copy_(torch.tensor(cal["open_shift"], dtype=torch.float32))
    return model


def check_budget_v13(model: nn.Module, max_params: int = 2_000_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total