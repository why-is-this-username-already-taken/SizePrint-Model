#!/usr/bin/env python3
"""生成 SizePrint v8 架构候选对比柱状图（风格对齐之前的 2×3 dashboard）。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "架构候选对比_v8.png"

# 与之前 dashboard_round4 完全一致的配色
COLORS = ["#9AA0A6", "#E9B44C", "#F4A259", "#2EC4B6", "#159A8C"]
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
fm.fontManager.addfont(FONT_PATH)
fm.fontManager.addfont(FONT_BOLD)
FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

# ---- 精确参数计算（与 model.py 的计费口径一致：只计可训练参数） ----
V = 17781
D = 104
TOTAL_V7 = 1_987_953
VOCAB_V7 = V * D  # 1,849,224
REST_V7 = TOTAL_V7 - VOCAB_V7  # 138,729

# A：词表 17781×48 + 48→104 投影，其余保持 v7
A_vocab = V * 48
A_proj = 48 * D + D
A_total = A_vocab + A_proj + REST_V7

# B：低秩嵌入 + 4 个深度可分离残差卷积块(d=128) + 原 pooling/MLP/heads
B_vocab = V * 48
B_proj = 48 * 128 + 128
B_conv = 4 * ((128 * 3 + 128) + (128 * 128 + 128) + (2 * 128))  # dw + pw + LN
B_attn = (128 * 16 + 16) + (16 * 1 + 1)
B_mlp = (800 * 160 + 160) + (160 * 96 + 96) + 2 * 96
B_heads = 1164 + 194 + 3298
B_struct_emb = 64
B_total = B_vocab + B_proj + B_conv + B_attn + B_struct_emb + B_mlp + B_heads

# C：B + 分块注意力（每块 mean/max -> 64 维，再块级 attention 拼进 MLP）
C_chunk_proj = 256 * 64 + 64
C_chunk_attn = (64 * 16 + 16) + (16 * 1 + 1)
C_mlp = (864 * 160 + 160) + (160 * 96 + 96) + 2 * 96
C_total = B_total + C_chunk_proj + C_chunk_attn + (C_mlp - B_mlp)

# D：低秩嵌入(48->96) + 4 层微型 Transformer(d=96, 2头, FFN 192) + mean/max pooling
D_vocab = V * 48
D_proj = 48 * 96 + 96
D_pos = 512 * 96
layer = (
    (96 * 96 + 96)                 # Q
    + (96 * 96 + 96)               # K
    + (96 * 96 + 96)               # V
    + (96 * 96 + 96)               # O
    + 2 * 96                       # LN1/LN2
    + (96 * 192 + 192)             # FFN up
    + (192 * 96 + 96)              # FFN down
)
D_trans = 4 * layer
D_mlp = (224 * 160 + 160) + (160 * 96 + 96) + 2 * 96
D_total = D_vocab + D_proj + D_pos + D_trans + 64 + D_mlp + B_heads

candidates = ["v7 现状", "A 低秩嵌入", "B A+DPCNN", "C B+分块注意力", "D 低秩+微型 Transformer"]
xlabels = ["v7 现状", "A 低秩嵌入", "B A+DPCNN", "C B+分块\n注意力", "D 低秩+微型\nTransformer"]

totals = np.array([TOTAL_V7, A_total, B_total, C_total, D_total]) / 1e4
computes = np.array([TOTAL_V7 - VOCAB_V7, A_total - A_vocab, B_total - B_vocab, C_total - B_vocab, D_total - D_vocab]) / 1e4
shares = np.array([VOCAB_V7 / TOTAL_V7, A_vocab / A_total, B_vocab / B_total, B_vocab / C_total, D_vocab / D_total]) * 100

# 定性评分（明确标注估算，不是训练结果）
speed = np.array([100, 106, 80, 72, 52], dtype=float)
long_range = np.array([2.0, 2.0, 4.0, 4.3, 4.8], dtype=float)
generalization = np.array([4.2, 4.3, 4.0, 3.7, 2.8], dtype=float)

panels = [
    ("总参数量（万，实算；硬上限 200 万）", totals, "{:.1f}", False, "上限 200 万", "#A93226"),
    ("非嵌入计算参数（万，实算；适度高更好）", computes, "{:.1f}", False, "↑ 适度越高越好", "#1F6F5C"),
    ("词表嵌入占总量（%，实算；越低越省预算）", shares, "{:.1f}%", False, "↓ 越低越省预算", "#1F6F5C"),
    ("速度相对分（现状=100，估算；越高越好）", speed, "{:.0f}", True, "↑ 越高越好", "#1F6F5C"),
    ("长距离 / 顺序建模（0–5，估算；越高越好）", long_range, "{:.1f}", True, "↑ 越高越好", "#1F6F5C"),
    ("小样本抗过拟合（0–5，估算；越高越好）", generalization, "{:.1f}", True, "↑ 越高越好", "#1F6F5C"),
]

fig, axes = plt.subplots(2, 3, figsize=(20.85, 11.06), dpi=100)
fig.patch.set_facecolor("white")
fig.suptitle("SizePrint v8 架构候选对比（2M 参数预算；参数实算，评分为定性估算）",
             fontsize=24, y=0.972)

for ax, (title, vals, fmt, is_score, direction, dir_color) in zip(axes.flat, panels):
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, width=0.62, color=COLORS, zorder=3)
    ax.set_title(title, fontsize=17.5, pad=14)
    ax.text(
        0.03, 0.955, direction, transform=ax.transAxes,
        fontsize=11.2, color=dir_color, fontweight="bold",
        ha="left", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=dir_color,
                  linewidth=1.0, alpha=0.88),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=12.8)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(1.0)

    top = max(vals)
    if title.startswith("总参数量"):
        ax.set_ylim(0, 245)
        ax.axhline(200, color="#C0392B", linestyle="--", linewidth=1.3, alpha=0.55, zorder=2)
    elif is_score:
        ax.set_ylim(0, max(5.3, top * 1.25))
    else:
        ax.set_ylim(0, top * 1.27)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (ax.get_ylim()[1] * 0.012),
                fmt.format(v), ha="center", va="bottom", fontsize=11.5, color="#222222")

fig.text(0.5, 0.018,
         "注：箭头/标签为指标方向；A/B/C/D 参数按与 model.py 相同口径的公式实算；后 3 个评分面板为架构定性估算，不是训练结果。",
         ha="center", fontsize=12, color="#555555")
fig.subplots_adjust(left=0.055, right=0.985, top=0.895, bottom=0.11, wspace=0.18, hspace=0.40)
fig.savefig(OUT, dpi=100, facecolor="white")
print("saved", OUT)
print("totals(万):", [round(float(x), 1) for x in totals])
print("compute(万):", [round(float(x), 1) for x in computes])
print("share(%):", [round(float(x), 1) for x in shares])