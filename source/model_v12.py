#!/usr/bin/env python3
"""SizePrint V12：在 V10 轻量主干上做两处面向泛化的结构优化。

1. 多层特征残差融合：把前两层卷积块输出的全局 mean/max 汇总，投影成低维向量后
   加到池化 trunk 上；输出层零初始化，暖启动时不破坏 V10 已有行为。
2. 家族/公开属性门控的残差专家：用分类头预测出的模型家族概率与公开/闭源概率
   作为门控，把一族小的残差预测加到 log10 回归结果上。门控 detach，避免回归损失
   反向干扰辅助分类头；它相当于把 V10 事后校准的家族/公开偏移搬进网络里联合学习。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v9 import pool_segment
from model_v10 import SizePrintV10


class SizePrintV12(SizePrintV10):
    def __init__(
        self,
        *args,
        num_fusion_layers: int = 2,
        layer_fuse_dim: int = 24,
        family_moe_hidden: int = 12,
        use_family_moe: bool = True,
        use_open_expert: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_fusion_layers = min(int(num_fusion_layers), len(self.conv_blocks))
        self.layer_fuse_dim = int(layer_fuse_dim)
        self.use_family_moe = bool(use_family_moe and self.use_family_aux)
        self.use_open_expert = bool(use_open_expert and self.use_open_aux)

        summary_dim = self.num_fusion_layers * 2 * self.embed_dim
        if summary_dim > 0:
            self.layer_fuse_proj = nn.Sequential(
                nn.LayerNorm(summary_dim),
                nn.Linear(summary_dim, self.layer_fuse_dim),
                nn.GELU(),
            )
            self.layer_fuse_out = nn.Linear(2 * self.layer_fuse_dim, self.trunk_dim)
            nn.init.zeros_(self.layer_fuse_out.weight)
            nn.init.zeros_(self.layer_fuse_out.bias)
        else:
            self.layer_fuse_proj = None
            self.layer_fuse_out = None

        if self.use_family_moe:
            self.family_moe = nn.Sequential(
                nn.Linear(self.trunk_dim, int(family_moe_hidden)),
                nn.GELU(),
                nn.Linear(int(family_moe_hidden), self.family_classes),
            )
            nn.init.zeros_(self.family_moe[-1].weight)
            nn.init.zeros_(self.family_moe[-1].bias)
        else:
            self.family_moe = None

        if self.use_open_expert:
            self.open_expert = nn.Linear(self.trunk_dim, self.open_classes)
            nn.init.zeros_(self.open_expert.weight)
            nn.init.zeros_(self.open_expert.bias)
        else:
            self.open_expert = None

    def _encode_segment_with_layers(self, ids):
        bsz, seq_len = ids.shape
        if seq_len == 0:
            zero_pool = torch.zeros(
                bsz, self.seg_dim, device=ids.device,
                dtype=self.token_low_rank.proj.weight.dtype,
            )
            zero_sum = torch.zeros(
                bsz, self.num_fusion_layers * 2 * self.embed_dim,
                device=ids.device, dtype=self.token_low_rank.proj.weight.dtype,
            )
            return zero_pool, zero_sum
        mask = ids.ne(self.pad_id)
        x = self.token_low_rank(ids) * mask.unsqueeze(-1).to(self.token_low_rank.proj.weight.dtype)
        layer_summaries = []
        for i, block in enumerate(self.conv_blocks):
            x = block(x, mask)
            if i < self.num_fusion_layers:
                m = mask.to(x.dtype).unsqueeze(-1)
                denom = m.sum(dim=1).clamp(min=1.0)
                mean = (x * m).sum(dim=1) / denom
                has_any = mask.any(dim=1, keepdim=True).to(x.dtype)
                neg = torch.full_like(x, -1e4)
                maxv = torch.max(torch.where(mask.unsqueeze(-1), x, neg), dim=1).values * has_any
                layer_summaries.append(torch.cat([mean, maxv], dim=-1))
        mean, maxv, std, cmean, cmax = pool_segment(x, mask, self.num_chunks, self.use_std_pool)
        pieces = [mean, maxv, self.attn_pool(x, mask)]
        if std is not None:
            pieces.append(std)
        pieces.extend([cmean, cmax])
        pooled = torch.cat(pieces, dim=-1)
        summary = torch.cat(layer_summaries, dim=-1) if layer_summaries else torch.zeros(
            bsz, 0, device=x.device, dtype=x.dtype
        )
        return pooled, summary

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
            gate = torch.softmax(family_logits, dim=-1).detach()
            expert_values = self.family_moe(trunk)
            log10_pred = log10_pred + (gate * expert_values).sum(dim=-1)
        if self.open_expert is not None and open_logits is not None:
            gate_open = torch.softmax(open_logits, dim=-1).detach()
            log10_pred = log10_pred + (gate_open * self.open_expert(trunk)).sum(dim=-1)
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
        parts["layer_fusion"] = n(self.layer_fuse_proj) + n(self.layer_fuse_out)
        parts["family_moe"] = n(self.family_moe)
        parts["open_expert"] = n(self.open_expert)
        parts["total"] = sum(v for k, v in parts.items() if k != "total")
        return parts


def build_model_v12_from_config(config: dict, pad_id: int = 0) -> SizePrintV12:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    from features_v8 import NUM_FINE_BINS

    model = SizePrintV12(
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
        num_fusion_layers=int(mc.get("num_fusion_layers", 2)),
        layer_fuse_dim=int(mc.get("layer_fuse_dim", 24)),
        family_moe_hidden=int(mc.get("family_moe_hidden", 12)),
        use_family_moe=bool(mc.get("use_family_moe", True)),
        use_open_expert=bool(mc.get("use_open_expert", True)),
    )
    cal = config.get("calibration") or {}
    if cal.get("family_shift") and model.calib_family_shift.shape[0] == len(cal["family_shift"]):
        with torch.no_grad():
            model.calib_family_shift.copy_(torch.tensor(cal["family_shift"], dtype=torch.float32))
    if cal.get("open_shift") and model.calib_open_shift.shape[0] == len(cal["open_shift"]):
        with torch.no_grad():
            model.calib_open_shift.copy_(torch.tensor(cal["open_shift"], dtype=torch.float32))
    return model


def check_budget_v12(model: nn.Module, max_params: int = 2_000_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total