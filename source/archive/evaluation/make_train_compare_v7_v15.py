#!/usr/bin/env python3
"""V7 (Flash) vs V15 (Pro) 内部训练对比图：验证指标 + 误差分布 + 分档误差 + 训练成本。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent

PAPER = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#625d52"
ORANGE = "#f4511e"
GRAY = "#9a9384"
GRID = "#11110f"

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
fm.fontManager.addfont(FONT_PATH)
fm.fontManager.addfont(FONT_BOLD)
FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

v7_eval = json.loads((HERE / "checkpoints_tune_hub3" / "eval_val.json").read_text())
v15_eval = json.loads((HERE / "_runs" / "v15_c_combo_e1" / "eval_best.json").read_text())
v7_pred = pd.read_parquet(HERE / "checkpoints_tune_hub3" / "val_predictions.parquet")
v15_pred = pd.read_parquet(HERE / "_runs" / "v15_c_combo_e1" / "val_predictions.parquet")


def style(ax, title, hint=None):
    ax.set_facecolor(PANEL)
    ax.set_title(title, loc="left", fontsize=15.5, color=INK, fontweight="bold", pad=16)
    for s in ax.spines.values():
        s.set_color(INK)
        s.set_linewidth(0.8)
        s.set_alpha(0.55)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=3)
    ax.grid(axis="y", color=GRID, alpha=0.12, linewidth=0.7)
    ax.set_axisbelow(True)
    if hint:
        ax.text(1.0, 1.012, hint, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color=INK,
                bbox=dict(boxstyle="square,pad=0.32", facecolor=PANEL,
                          edgecolor=INK, linewidth=0.7, alpha=0.9))


def bar_panel(fig, pos, title, hint, vals, fmt, ylim_top):
    ax = fig.add_subplot(*pos)
    style(ax, title, hint)
    xs = [0, 1]
    colors = [GRAY, ORANGE]
    ax.bar(xs, vals, width=0.5, color=colors, zorder=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + ylim_top * 0.025, fmt % v, ha="center", va="bottom",
                fontsize=13, color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["V7 · Flash", "V15 · Pro"], fontsize=11, color=INK)
    ax.set_ylim(0, ylim_top)
    ax.set_yticks([])
    return ax


def main():
    fig = plt.figure(figsize=(16.8, 10.6), dpi=200)
    fig.patch.set_facecolor(PAPER)

    # ---- header ----
    fig.text(0.035, 0.986, "SIZEPRINT / INTERNAL TRAINING REPORT", fontsize=10.5,
             color=MUTED, ha="left", va="top")
    fig.text(0.965, 0.986, "FIG. T1 · V7 (FLASH) vs V15 (PRO) · 2026.12.26", fontsize=10.5,
             color=MUTED, ha="right", va="top")
    # SizePrint LOGO：墨色方块 + 右下角橙色小方块（与网页 brand-mark 一致）
    fig.add_artist(plt.Rectangle((0.036, 0.9238), 0.0167, 0.0264, transform=fig.transFigure,
                                 facecolor=INK, edgecolor="none", zorder=5))
    fig.add_artist(plt.Rectangle((0.0482, 0.9185), 0.0078, 0.0124, transform=fig.transFigure,
                                 facecolor=ORANGE, edgecolor="none", zorder=6))
    fig.text(0.062, 0.957, "V7（Flash） vs V15（Pro）训练对比", fontsize=25, fontweight="bold",
             color=INK, ha="left", va="top")
    fig.text(0.062, 0.902,
             "同一验证集：73,023 条回答 / 32 个模型 · V7 取验证集最好的一轮（epoch 7），V15 为 epoch 1 末权重",
             fontsize=11.5, color=MUTED, ha="left", va="top")

    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.80, bottom=0.19,
                          hspace=0.42, wspace=0.20)

    # ---- row 1: 三个指标柱状 ----
    mae7, mae15 = v7_eval["mae_log10"], v15_eval["mae_log10"]
    w27, w215 = v7_eval["within_2x"] * 100, v15_eval["within_2x"] * 100
    md7, md15 = v7_eval["median_factor_error"], v15_eval["median_factor_error"]

    bar_panel(fig, (gs[0, 0],), "平均误差 MAE（log10）", "↓ 越低越好",
              [mae7, mae15], "%.4f", max(mae7, mae15) * 1.30)
    bar_panel(fig, (gs[0, 1],), "两倍以内命中率", "↑ 越高越好",
              [w27, w215], "%.1f%%", max(w27, w215) * 1.30)
    bar_panel(fig, (gs[0, 2],), "中位误差倍数", "↓ 越低越好",
              [md7, md15], "%.2f×", max(md7, md15) * 1.30)

    # ---- row 2, left: 误差累积分布 ----
    ax = fig.add_subplot(gs[1, 0])
    style(ax, "误差累积分布（|log10 误差| ≤ x）", None)
    e7 = v7_pred["abs_log10_error"].values
    e15 = v15_pred["abs_log10_error"].values
    xs = np.linspace(0, 1.4, 500)
    ax.plot(xs, [(e7 <= x).mean() * 100 for x in xs], color=GRAY, linewidth=2.4, label="V7 · Flash")
    ax.plot(xs, [(e15 <= x).mean() * 100 for x in xs], color=ORANGE, linewidth=2.4, label="V15 · Pro")
    x2 = np.log10(2)
    ax.axvline(x2, color=INK, linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.7)
    ax.text(x2 - 0.02, 99, "2× 线", fontsize=10, color=INK, ha="right", va="top")
    ax.scatter([x2, x2], [w27, w215], s=26, color=[GRAY, ORANGE], zorder=5)
    ax.text(0.345, 27, f"2× 以内：V7 {w27:.1f}% → V15 {w215:.1f}%", fontsize=10.5, color=INK)
    ax.set_xlim(0, 1.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("|log10 误差|", fontsize=10.5, color=MUTED)
    ax.set_ylabel("累计占比 %", fontsize=10.5, color=MUTED)
    ax.legend(loc="lower right", fontsize=10.5, frameon=False)

    # ---- row 2, middle: 分档 MAE ----
    ax = fig.add_subplot(gs[1, 1])
    style(ax, "按参数量分档的 MAE（12 档，B）", None)
    b7 = [v7_eval["by_bin"][str(i)]["mae_log10"] for i in range(12)]
    b15 = [v15_eval["by_bin"][str(i)]["mae_log10"] for i in range(12)]
    edges = [1.24, 2.624, 5.553, 11.75, 24.87, 52.62, 111.36, 235.65, 498.66,
             1055.25, 2233.08, 4725.54, 10000.0]
    labels = ["1.2–2.6", "2.6–5.6", "5.6–12", "12–25", "25–53", "53–111",
              "111–236", "236–499", "499–1k", "1k–2.2k", "2.2k–4.7k", "4.7k–10k"]
    xi = np.arange(12)
    ax.plot(xi, b7, color=GRAY, marker="o", markersize=4, linewidth=1.8, label="V7 · Flash")
    ax.plot(xi, b15, color=ORANGE, marker="o", markersize=4, linewidth=1.8, label="V15 · Pro")
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.6)
    ax.set_ylabel("MAE（log10）", fontsize=10.5, color=MUTED)
    ax.legend(loc="upper right", fontsize=10, frameon=False)

    # ---- row 2, right: 训练配置与成本 ----
    ax = fig.add_subplot(gs[1, 2])
    style(ax, "训练配置与成本", None)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(False)
    rows = [
        ("参数量", "1,986,983", "1,998,825"),
        ("训练轮数", "10 epoch", "1 epoch"),
        ("batch size", "128", "48"),
        ("每轮耗时", "≈ 104 s", "303 s"),
        ("总训练耗时", "1,041 s", "303 s"),
        ("训练样本", "664,340", "301,419"),
    ]
    y0 = 0.92
    ax.text(0.34, y0, "V7 · Flash", ha="center", va="top", fontsize=11, color=MUTED, fontweight="bold")
    ax.text(0.70, y0, "V15 · Pro", ha="center", va="top", fontsize=11, color=ORANGE, fontweight="bold")
    ax.plot([0.02, 0.98], [y0 - 0.085, y0 - 0.085], color=INK, alpha=0.45, linewidth=0.8)
    for i, (name, a, b) in enumerate(rows):
        y = y0 - 0.16 - i * 0.105
        ax.text(0.03, y, name, ha="left", va="center", fontsize=10.2, color=INK)
        ax.text(0.34, y, a, ha="center", va="center", fontsize=10.8, color=INK)
        ax.text(0.70, y, b, ha="center", va="center", fontsize=10.8, color=ORANGE, fontweight="bold")
        if i < len(rows) - 1:
            ax.plot([0.02, 0.98], [y - 0.0525, y - 0.0525], color=INK, alpha=0.12, linewidth=0.6)
    ax.text(0.03, 0.025, "注：V15 另有判卷头 65,702 参数（合计 2,064,527），表内只比称重主干",
            fontsize=8.3, color=MUTED, ha="left", va="bottom")

    # ---- footer ----
    fig.text(0.045, 0.055,
             "口径：同一套 73,023 条验证回答 / 32 个模型（按模型留出）。MAE=log10 空间平均绝对误差；中位误差倍数=10^|误差| 的中位数；"
             "分档样本量 448 / 199 / 6,893 / 10,165 / 8,228 / 10,519 / 15,147 / 10,289 / 827 / 6,715 / 3,282 / 311。",
             fontsize=9.2, color=MUTED, ha="left", va="bottom")
    fig.text(0.045, 0.028,
             "数据：checkpoints_tune_hub3/eval_val.json · _runs/v15_c_combo_e1/eval_best.json · 两者的 val_predictions.parquet · V7 train.log",
             fontsize=9.2, color=MUTED, ha="left", va="bottom")

    out = HERE / "训练对比_V7_vs_V15.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()