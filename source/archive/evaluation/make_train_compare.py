#!/usr/bin/env python3
"""给 V7 和 V15 各生成一张内部用的训练对比图（训练集 vs 验证集，指标随 epoch / step 的变化）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent

PAPER = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#625d52"
ORANGE = "#f4511e"
ORANGE_SOFT = "#f4511e55"
LINE = "#11110f"

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
fm.fontManager.addfont(FONT_PATH)
fm.fontManager.addfont(FONT_BOLD)
FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False


def style_axis(ax, title, hint):
    ax.set_facecolor(PANEL)
    ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=14)
    ax.text(1.0, 1.015, hint, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=11, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=3)
    ax.grid(color=INK, alpha=0.10, linewidth=0.7)
    ax.set_axisbelow(True)


def sheet_header(fig, model, sub, badge="内部 INTERNAL"):
    fig.text(0.035, 0.955, f"SizePrint {model} — 训练过程对比", fontsize=24,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.035, 0.885, sub, fontsize=12.5, color=MUTED, ha="left", va="top")
    fig.text(0.965, 0.955, badge, fontsize=11.5, color=ORANGE, ha="right",
             va="top", fontweight="bold")


def legend_row(fig, y=0.055):
    fig.text(0.035, y + 0.012, "—", color=ORANGE, fontsize=20, fontweight="bold")
    fig.text(0.052, y + 0.012, "训练集（train）", fontsize=11.5, color=INK)
    fig.text(0.205, y + 0.012, "—", color=INK, fontsize=20, fontweight="bold")
    fig.text(0.222, y + 0.012, "验证集（val）", fontsize=11.5, color=INK)


# --------------------------------------------------------------------------- V7
def make_v7():
    rows = [json.loads(line) for line in open(HERE / "checkpoints_tune_hub3" / "train_log.jsonl")]
    ep = np.array([r["epoch"] for r in rows])
    metrics = [
        ("loss", "① 损失 Loss", "越低越好 ↓", "%.3f"),
        ("mae_log10", "② 误差 MAE（log10）", "越低越好 ↓", "%.4f"),
        ("within_2x", "③ 两倍以内命中率 %", "越高越好 ↑", "%.1f"),
    ]
    fig = plt.figure(figsize=(16.5, 6.4), dpi=200)
    fig.patch.set_facecolor(PAPER)
    sheet_header(fig, "V7 (Flash)", "10 epochs · 1.98M 参数 · 取验证集最好的一轮（epoch 7，val MAE 0.5196）作最终权重")

    for i, (key, title, hint, fmt) in enumerate(metrics):
        ax = fig.add_subplot(1, 3, i + 1)
        tr = np.array([r["train"][key] for r in rows], dtype=float)
        va = np.array([r["val"][key] for r in rows], dtype=float)
        if key == "within_2x":
            tr, va = tr * 100, va * 100
        style_axis(ax, title, hint)
        ax.plot(ep, tr, color=ORANGE, linewidth=2.2, marker="o", markersize=4.5, label="train")
        ax.plot(ep, va, color=INK, linewidth=2.0, marker="s", markersize=4.0, label="val")
        ax.set_xticks(ep)
        ax.set_xlim(0.5, 11.4)
        ax.set_xlabel("epoch", color=MUTED, fontsize=10.5)
        bi = int(np.argmin([r["val"]["mae_log10"] for r in rows])) if key == "mae_log10" else None
        if bi is not None:
            ax.scatter([ep[bi]], [va[bi]], s=110, facecolor="none", edgecolor=ORANGE,
                       linewidth=2.0, zorder=5)
        ax.text(ep[-1], va[-1], f" {fmt % va[-1]}", fontsize=10.5, color=INK,
                ha="left", va="center")
        ax.text(ep[-1], tr[-1], f" {fmt % tr[-1]}", fontsize=10.5, color=ORANGE,
                ha="left", va="center")
    fig.subplots_adjust(left=0.05, right=0.975, top=0.77, bottom=0.17, wspace=0.22)
    legend_row(fig)
    fig.text(0.5, 0.035, "数据：checkpoints_tune_hub3/train_log.jsonl（每 epoch 的平均 train / val 指标，val = 73,023 行 / 32 模型）",
             fontsize=10, color=MUTED, ha="center")
    out = HERE / "训练对比_V7.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print("saved", out)


# -------------------------------------------------------------------------- V15
def smooth(y, w=250):
    k = np.ones(w) / w
    v = np.convolve(y, k, mode="valid")
    x = np.arange(w // 2, w // 2 + len(v))
    return x, v


def make_v15():
    meta = json.loads(open(HERE / "_runs" / "v15_c_combo_e1" / "train_log.jsonl").read())
    steps = [json.loads(l) for l in open(HERE / "_runs" / "v15_c_combo_e1" / "train_steps.jsonl")]
    st = np.array([s["step"] for s in steps])
    metrics = [
        ("loss", "① 损失 Loss", "越低越好 ↓", "%.3f"),
        ("mae_log10", "② 误差 MAE（log10）", "越低越好 ↓", "%.4f"),
        ("within_2x", "③ 两倍以内命中率 %", "越高越好 ↑", "%.1f"),
    ]
    fig = plt.figure(figsize=(16.5, 6.4), dpi=200)
    fig.patch.set_facecolor(PAPER)
    sheet_header(fig, "V15 (Pro)",
                 "1 epoch · 6,280 steps · 1,998,825 参数 · 训练曲线为 250 步滑动平均，val 只有轮末 1 个点")

    for i, (key, title, hint, fmt) in enumerate(metrics):
        ax = fig.add_subplot(1, 3, i + 1)
        y = np.array([s[key] for s in steps], dtype=float)
        if key == "within_2x":
            y = y * 100
        xs, ys = smooth(y, 250)
        style_axis(ax, title, hint)
        ax.plot(xs[::8], ys[::8], color=ORANGE, linewidth=2.0)
        v = float(meta["val"][key]) * (100 if key == "within_2x" else 1)
        ax.scatter([st[-1]], [v], marker="s", s=55, color=INK, zorder=5)
        ax.axhline(v, color=INK, linewidth=1.2, linestyle=(0, (4, 3)), alpha=0.85)
        lo, hi = min(ys.min(), v), max(ys.max(), v)
        pad = (hi - lo) * 0.12
        ax.set_ylim(lo - pad, hi + pad)
        above = v <= ys.max()
        ax.text(st[-1] - 60, v + (0.04 if above else -0.04) * (hi - lo),
                f"val {fmt % v}", fontsize=10.5, color=INK, ha="right",
                va="bottom" if above else "top")
        ax.set_xlabel("step", color=MUTED, fontsize=10.5)

    fig.subplots_adjust(left=0.05, right=0.975, top=0.77, bottom=0.17, wspace=0.22)
    legend_row(fig)
    fig.text(0.5, 0.035, "数据：_runs/v15_c_combo_e1/train_steps.jsonl + train_log.jsonl（val = 同一套 73,023 行 / 32 模型）",
             fontsize=10, color=MUTED, ha="center")
    out = HERE / "训练对比_V15.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    make_v7()
    make_v15()