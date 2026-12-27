#!/usr/bin/env python3
"""生成旧特征基线 vs V7 三个版本的统一验证集对比图（2×3 柱状面板）。"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "特征基线_vs_V7对比.png"

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
fm.fontManager.addfont(FONT_PATH)
fm.fontManager.addfont(FONT_BOLD)
FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

SOURCES = [
    ("旧特征基线", "baseline_ridge_eval_val.json"),
    ("V7 bal10", "checkpoints_tune_bal10/eval_val.json"),
    ("V7 strong", "checkpoints_tune_strong/eval_val.json"),
    ("V7 hub3", "checkpoints_tune_hub3/eval_val.json"),
]
XLABELS = ["旧特征基线\nRidge 2048维", "V7 bal10\n第一轮最优", "V7 strong\n第二轮", "V7 hub3\n当前线上"]
COLORS = ["#9AA0A6", "#E9B44C", "#F4A259", "#2EC4B6"]

data = [json.loads((HERE / f).read_text(encoding="utf-8")) for _, f in SOURCES]

panels = [
    ("平均误差 MAE（log10，越低越好）", "mae_log10", "{:.3f}", "↓ 越低越好", "#1F6F5C"),
    ("中位误差倍数（越低越好）", "median_factor_error", "{:.2f}×", "↓ 越低越好", "#1F6F5C"),
    ("两倍以内命中率（越高越好）", "within_2x", "{:.1%}", "↑ 越高越好", "#1F6F5C"),
    ("秩相关 Spearman（越高越好）", "spearman_log10", "{:.3f}", "↑ 越高越好", "#1F6F5C"),
    ("每模型等权 MAE（越低越好）", "macro_model_mae_log10", "{:.3f}", "↓ 越低越好", "#1F6F5C"),
    ("每模型等权中位误差倍数（越低越好）", "macro_model_median_factor_error", "{:.2f}×", "↓ 越低越好", "#1F6F5C"),
]

fig, axes = plt.subplots(2, 3, figsize=(20.85, 11.06), dpi=100)
fig.patch.set_facecolor("white")
fig.suptitle("旧特征模型 vs V7 三个版本：同一验证集公平对比", fontsize=25, y=0.972)

x = np.arange(len(SOURCES))
for ax, (title, key, fmt, direction, dir_color) in zip(axes.flat, panels):
    vals = np.array([float(d[key]) for d in data])
    bars = ax.bar(x, vals, width=0.60, color=COLORS, zorder=3,
                  edgecolor="#333333", linewidth=0.8)
    ax.set_title(title, fontsize=17.5, pad=14)
    ax.text(
        0.03, 0.955, direction, transform=ax.transAxes,
        fontsize=11.2, color=dir_color, fontweight="bold",
        ha="left", va="top", zorder=6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=dir_color,
                  linewidth=1.0, alpha=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(XLABELS, fontsize=11.8)
    ax.tick_params(axis="y", labelsize=12.5)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(1.0)

    top = max(vals)
    bot = min(0.0, float(vals.min()))
    if key == "spearman_log10":
        ax.set_ylim(min(-0.15, bot - 0.08), 0.78)
        ax.axhline(0, color="#555555", linewidth=1.0, zorder=2)
    elif key in ("within_2x",):
        ax.set_ylim(0, 0.50)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    elif key == "median_factor_error":
        ax.set_ylim(0, top * 1.24)
    elif key == "macro_model_median_factor_error":
        ax.set_ylim(0, top * 1.22)
    else:
        ax.set_ylim(0, top * 1.24)

    for bar, v in zip(bars, vals):
        y = bar.get_height()
        offset = ax.get_ylim()[1] * 0.015
        va = "bottom"
        if y < 0:
            va = "top"; offset = -offset
        ax.text(bar.get_x() + bar.get_width() / 2, y + offset, fmt.format(v),
                ha="center", va=va, fontsize=11.8, color="#222222", fontweight="bold")

fig.text(0.5, 0.038,
         "口径：全部在同一套新分层验证集上评估（73,023 条回答 / 32 个未参与训练的模型）。"
         "旧特征基线是把旧网页的 2048 维 Ridge 权重在新验证集上重跑；旧网页 0.4642 是旧 50k 口径，不能直接对比。",
         ha="center", fontsize=11.8, color="#555555")
fig.text(0.5, 0.014,
         "注：MAE 为 log10 空间平均绝对误差；中位误差倍数 = 10^|误差| 的中位数；每模型等权指标先按 32 个模型分别计算再平均。",
         ha="center", fontsize=11.0, color="#777777")
fig.subplots_adjust(left=0.055, right=0.985, top=0.885, bottom=0.13, wspace=0.19, hspace=0.42)
fig.savefig(OUT, dpi=100, facecolor="white")
print("saved", OUT)
for key in ["mae_log10", "median_factor_error", "within_2x", "spearman_log10", "macro_model_mae_log10", "macro_model_median_factor_error"]:
    print(key, [round(float(d[key]), 4) for d in data])