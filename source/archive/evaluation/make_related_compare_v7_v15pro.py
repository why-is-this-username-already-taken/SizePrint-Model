#!/usr/bin/env python3
"""RELATED WORK 对比图（复刻原 FIG.04 风格）：新增 V7 / V15 Pro 快速 / V15 Pro 精准，其余方案不变。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent

BG = "#f0ede2"
PANEL = "#f8f3e9"
INK = "#12110a"
MUTED = "#57524a"
GRID = "#d6d1c5"
ORANGE = "#f3511d"
LRULE = "#2a2720"

FONT_SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
if not Path(FONT_BOLD).exists():
    FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
for path in (FONT_SANS, FONT_BOLD):
    fm.fontManager.addfont(path)
SANS = fm.FontProperties(fname=FONT_SANS).get_name()
plt.rcParams["font.family"] = SANS
plt.rcParams["axes.unicode_minus"] = False

# 像素到数据坐标（原图 2715×1440：x 每格 474px，y 每分 8.86px，圆半径 54px，外环 65px）
PX_X = 474.0
PX_Y = 8.86
S_INNER = (108 * 72 / 150) ** 2     # 圆直径 108px -> pt^2
S_OUTER = (130 * 72 / 150) ** 2     # 外环直径 130px


def draw_brand_mark(fig, x0, y0, side_px, fig_w=2715.0, fig_h=1440.0, zorder=8):
    """网页 brand-mark：墨色方块 + 右下角橙色小方块（略探出）。"""
    w = side_px / fig_w
    h = side_px / fig_h
    o = side_px * 7 / 15
    off = side_px * 3 / 15
    fig.add_artist(Rectangle((x0, y0), w, h, transform=fig.transFigure,
                             facecolor=INK, edgecolor="none", zorder=zorder))
    fig.add_artist(Rectangle((x0 + w - o / fig_w + off / fig_w, y0 - off / fig_h),
                             o / fig_w, o / fig_h, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=zorder + 1))


def main():
    fig = plt.figure(figsize=(18.1, 9.6), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- header ----
    fig.text(0.035, 0.980, "SIZEPRINT / PARAMETER SCALE", fontsize=11.5, color=MUTED,
             ha="left", va="top")
    fig.text(0.965, 0.980, "FIG. 04 · RELATED WORK / DEC 26, 2026", fontsize=11.5, color=MUTED,
             ha="right", va="top")
    fig.add_artist(Line2D([0.035, 0.965], [0.9566, 0.9566], color=LRULE, linewidth=1.4))

    # ---- title with logo ----
    draw_brand_mark(fig, 0.035, 0.906, 26)
    fig.text(0.0553, 0.915, "五个参数量推断方案：单任务成本 vs 公开得分", fontsize=25.5,
             fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.0553, 0.869,
             "越靠左单任务成本越低，越靠上得分 / 准确率越高 · 2026.12.26",
             fontsize=11.5, color=MUTED, ha="left", va="center")
    fig.text(0.088, 0.842, "公开得分 / 准确率（各自口径，%）  ↑ 越高越好", fontsize=12.5,
             color=INK, ha="left", va="center")

    # ---- plot area ----
    ax = fig.add_axes([0.0777, 0.1854, 0.8903, 0.6153])
    ax.set_facecolor(PANEL)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 100)

    xticks = [0, 1, 2, 3, 4]
    xticklabels = ["1 条回答", "训练分类器", "1,400 题", "多文本片段", "百万级调用"]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=14, color=INK)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([str(v) for v in range(0, 101, 20)], fontsize=11.5, color=MUTED)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(True, color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(1.3)

    # ---- data points ----
    # kind: 'sz' = SizePrint 家族（橙色外环，内圈墨线）；'other' = 其他方案（单墨线圈）
    points = [
        dict(x=-0.20, y=36.88, name="V7 · Flash", sub="两倍以内 36.9%",
             name_color=ORANGE, kind="sz", inner="logo", name_fs=11.5, sub_fs=9.8),
        dict(x=0.20, y=38.44, name="V15 Pro · 快速", sub="两倍以内 38.4%",
             name_color=INK, kind="sz", inner="logo", name_fs=11.5, sub_fs=9.8),
        dict(x=1.08, y=57.31, name="V15 Pro · 精准", sub="50 题 · 两倍以内 57.3%",
             name_color=INK, kind="sz", inner="logo", name_fs=13, sub_fs=10.2, sub_right=True),
        dict(x=1.0, y=38.0, name="From Text to Source", sub="训练分类器 · 6 档 F1 38%",
             name_color=INK, kind="other", inner="F", name_fs=13, sub_fs=10.2),
        dict(x=2.0, y=72.0, name="IKP", sub="1,400 题 · 两倍以内 72%",
             name_color=INK, kind="other", inner="I", name_fs=13, sub_fs=10.2),
        dict(x=3.0, y=90.0, name="流行文本记忆", sub="多文本片段 · 成对判断约 90%",
             name_color=INK, kind="other", inner="M", name_fs=13, sub_fs=10.2),
        dict(x=4.0, y=75.0, name="NightVision", sub="大规模采样 · 平均相对误差 25%",
             name_color=INK, kind="other", inner="NV", name_fs=13, sub_fs=10.2),
    ]

    # ---- 折线（原图连点风格）：V7 → V15 快速 → V15 精准 → IKP → 流行文本记忆 → NightVision ----
    line_pts = [p for p in points if p["name"] != "From Text to Source"]
    ax.plot([p["x"] for p in line_pts], [p["y"] for p in line_pts],
            color=ORANGE, linewidth=2.0, solid_capstyle="round", zorder=2)

    # ---- markers & labels ----
    for p in points:
        x, y = p["x"], p["y"]
        if p["kind"] == "sz":
            ax.scatter([x], [y], s=S_OUTER, facecolors="none", edgecolors=ORANGE,
                       linewidths=1.9, zorder=3)
        ax.scatter([x], [y], s=S_INNER, facecolors=PANEL, edgecolors=INK,
                   linewidths=0.95, zorder=4)

        if p["inner"] == "logo":
            # 圆内 LOGO：墨色方块 + 右下橙块
            bw, bh = 38 / PX_X, 38 / PX_Y
            bw2, bh2 = 16 / PX_X, 16 / PX_Y
            off = 4 / PX_X
            offy = 4 / PX_Y
            bx = x - bw / 2
            by = y - bh / 2
            ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=INK, edgecolor="none", zorder=5))
            ax.add_patch(Rectangle((bx + bw - bw2 + off, by - offy), bw2, bh2,
                                   facecolor=ORANGE, edgecolor="none", zorder=6))
        else:
            fs = 15 if len(p["inner"]) == 1 and p["inner"].isascii() else (
                14.5 if len(p["inner"]) == 2 else 13.2)
            ax.text(x, y - 0.2, p["inner"], ha="center", va="center", fontsize=fs,
                    color=INK, zorder=6)

        # name above circle
        name_off = (65 + 9) / PX_Y if p["kind"] == "sz" else (54 + 6) / PX_Y
        ax.text(x, y + name_off, p["name"], ha="center", va="bottom",
                fontsize=p["name_fs"], color=p["name_color"], zorder=6)
        # sub label
        if p.get("sub_right"):
            ax.text(x + (65 + 12) / PX_X, y - 0.6, p["sub"], ha="left", va="center",
                    fontsize=p["sub_fs"], color=MUTED, zorder=6)
        else:
            sub_off = (65 + 11) / PX_Y if p["kind"] == "sz" else (54 + 10) / PX_Y
            ax.text(x, y - sub_off, p["sub"], ha="center", va="top",
                    fontsize=p["sub_fs"], color=MUTED, zorder=6)

    # ---- x axis title ----
    fig.text(0.455, 0.134, "单任务成本（相对量级，越左越低）  ←", fontsize=15.5,
             color=INK, ha="center", va="center")

    # ---- footnotes ----
    fig.add_artist(Line2D([0.035, 0.965], [0.0854, 0.0854], color=LRULE, linewidth=1.1))
    fig.text(0.035, 0.049,
             "注：横轴为单任务成本的相对量级（1 条回答 → 训练分类器 → 1,400 题 → 多文本片段 → 百万级调用），不是统一价格；"
             "越靠左，单任务成本越低。V15 精准需做 50 题，按题数取在 1 条回答与 1,400 题之间的对数位置。",
             fontsize=9.6, color=MUTED, ha="left", va="center")
    fig.text(0.035, 0.029,
             "纵轴为各方案公开指标定位：V7 / V15 快速 = 单条回答两倍以内（行级 7.3 万条）；"
             "V15 精准 = 判卷+文笔、抽 50 题两倍以内（93 个开源模型）；IKP = 两倍以内；"
             "From Text to Source = 6 档规模分类 F1；流行文本记忆 = 成对大小判断；NightVision = 25% 误差折算 75 分。口径不同，不可直接横比。",
             fontsize=9.0, color=MUTED, ha="left", va="center")

    out = HERE / "成本得分对比_V7_V15Pro快速_精准.png"
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()