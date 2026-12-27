#!/usr/bin/env python3
"""更新日志三张图的手机竖版（1440 px 宽，与旧版移动端图一致的暖纸样式）。

输出到 SizePrint/assets/：
  log-v7-v15-pareto-mobile.png    图 5 相关工作定位（V7 / V15 Pro 快速 / 精准）
  log-v7-v15-accuracy-mobile.png  图 6 精准度对比
  log-v7-v15-train-mobile.png     图 7 训练对比
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "SizePrint" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

PAPER = "#f0ece2"
CARD = "#faf6ec"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#625d52"
ORANGE = "#f4511e"
ORANGE_LIGHT = "#f7a07e"
GRAY = "#9a9384"
TRACK = "#e3ddcd"
RULE = "#2a2720"

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
for _p in (FONT_REG, FONT_BOLD, "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"):
    fm.fontManager.addfont(_p)
FP_REG = fm.FontProperties(fname=FONT_REG)
FP_BOLD = fm.FontProperties(fname=FONT_BOLD)

W = 4.8          # 图宽（英寸）→ 1440 px @300dpi
DPI = 300
DX = 0.27        # 左右页边距
X0 = DX
X1 = W - DX
CW = X1 - X0


class Sheet:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W, h), dpi=DPI)
        self.fig.patch.set_facecolor(PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self._warn = []

    def y(self, top):
        """从上往下量的英寸 → 数据坐标。"""
        return self.h - top

    def text(self, x, top, s, size=7.5, color=INK, bold=False, ha="left",
             va="center", z=7):
        fp = (FP_BOLD if bold else FP_REG).copy()
        fp.set_size(size)
        t = self.ax.text(x, self.y(top), s, fontproperties=fp, color=color,
                         ha=ha, va=va, zorder=z)
        return t

    def rect(self, x, top, w, h, fc, ec="none", lw=0.9, z=2):
        return self.ax.add_patch(Rectangle((x, self.y(top + h)), w, h, facecolor=fc,
                                           edgecolor=ec, linewidth=lw, zorder=z))

    def line(self, x0, top0, x1, top1, color=INK, lw=0.8, ls="-", z=4, alpha=1.0):
        self.ax.plot([x0, x1], [self.y(top0), self.y(top1)], color=color, lw=lw,
                     ls=ls, zorder=z, alpha=alpha, solid_capstyle="butt")

    def logo(self, x, top, s, z=9):
        """SizePrint 标志：墨块 + 右下角橙色小块（略探出）。"""
        self.rect(x, top, s, s, INK, z=z)
        o = s * 7 / 15
        off = s * 3 / 15
        self.rect(x + s - o + off, top + s - o + off, o, o, ORANGE, z=z + 1)

    def circle(self, cx, top, r, fc="none", ec=INK, lw=0.9, z=4):
        return self.ax.add_patch(Circle((cx, self.y(top)), r, facecolor=fc,
                                        edgecolor=ec, linewidth=lw, zorder=z))

    def sz_marker(self, cx, top, r_out, r_in, logo_s):
        self.circle(cx, top, r_out, "none", ORANGE, lw=2.1, z=3)
        self.circle(cx, top, r_in, PANEL, INK, lw=0.85, z=4)
        self.logo(cx - logo_s / 2, top - logo_s / 2, logo_s)

    def letter_marker(self, cx, top, r, letter):
        self.circle(cx, top, r, PANEL, INK, lw=0.9, z=4)
        fs = 13 if len(letter) == 1 else 9.5
        self.text(cx, top - 0.01, letter, size=fs, ha="center", va="center")

    def header(self, eyebrow, right, title):
        self.text(X0, 0.24, eyebrow, size=7.4, color=MUTED)
        self.text(X1, 0.24, right, size=7.4, color=MUTED, ha="right")
        self.line(X0, 0.45, X1, 0.45, color=RULE, lw=1.0)
        self.logo(X0, 0.64, 0.23)
        self.text(X0 + 0.31, 0.765, title, size=15.2, bold=True)

    def check(self):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        for t in self.ax.texts:
            bb = t.get_window_extent(r)
            x0 = bb.x0 / DPI
            x1 = bb.x1 / DPI
            if x0 < 0.08 or x1 > W - 0.08:
                self._warn.append((t.get_text()[:28], round(x0, 2), round(x1, 2)))

    def save(self, name):
        self.check()
        out = OUT / name
        self.fig.savefig(out, facecolor=PAPER)
        plt.close(self.fig)
        print("saved", out)
        for w in self._warn:
            print("  OVERFLOW?", w)


def bar(s, x, top, w, h, frac, color, track=TRACK, z=5):
    s.rect(x, top, w, h, track, z=z)
    s.rect(x, top, max(w * frac, 0.01), h, color, z=z + 1)


# ---------------------------------------------------------------- 图 5 · 相关工作定位
def pareto_mobile():
    H = 13.66
    s = Sheet(H)
    s.header("SIZEPRINT / PARAMETER SCALE", "FIG. 04 · RELATED WORK", "五个方案：单任务成本 vs 公开得分")
    s.text(X0, 1.04, "越靠左成本越低，越靠上得分 / 准确率越高 · 2026.12.26", size=7.4, color=MUTED)

    # --- SizePrint 卡（三个点）---
    y0 = 1.36
    h = 3.92
    s.rect(X0, y0, CW, h, CARD, ec=ORANGE, lw=1.4, z=1)
    s.text(X0 + 0.36, y0 + 0.32, "SizePrint", size=10.2, color=ORANGE, bold=True)
    rows = [
        ("V7 · Flash", "单任务成本：1 条回答", 36.9, "两倍以内 36.9% · 单条回答", ORANGE),
        ("V15 Pro · 快速", "单任务成本：1 条回答", 38.4, "两倍以内 38.4% · 单条回答", INK),
        ("V15 Pro · 精准", "单任务成本：50 题（对数位置）", 57.3, "50 题 · 两倍以内 57.3%", INK),
    ]
    for i, (name, cost, val, cap, name_c) in enumerate(rows):
        rt = y0 + 0.62 + i * 1.07
        s.sz_marker(X0 + 0.42, rt + 0.36, 0.325, 0.265, 0.185)
        s.text(X0 + 0.86, rt + 0.21, name, size=8.8, color=name_c, bold=True)
        s.text(X0 + 0.86, rt + 0.53, cost, size=6.8, color=MUTED)
        s.text(X1 - 0.14, rt + 0.21, f"{val:.1f}", size=13.5, color=ORANGE, bold=True, ha="right")
        s.text(X1 - 0.14, rt + 0.55, "公开得分", size=6.2, color=MUTED, ha="right")
        bar(s, X0 + 0.86, rt + 0.78, X1 - 0.14 - (X0 + 0.86), 0.115, val / 100, ORANGE)
        s.text(X0 + 0.86, rt + 0.98, cap, size=6.3, color=MUTED)

    # --- 其余四个方案 ---
    others = [
        ("From Text to Source", "F", "单任务成本：训练分类器", 38.0, "训练分类器 · 6 档 F1 38%"),
        ("IKP", "I", "单任务成本：1,400 题", 72.0, "1,400 题 · 两倍以内 72%"),
        ("流行文本记忆", "M", "单任务成本：多文本片段", 90.0, "多文本片段 · 成对判断约 90%"),
        ("NightVision", "NV", "单任务成本：百万级调用", 75.0, "大规模采样 · 平均相对误差 25%"),
    ]
    top = y0 + h + 0.16
    ch = 1.60
    for name, initial, cost, val, cap in others:
        s.rect(X0, top, CW, ch, CARD, ec=INK, lw=0.9, z=1)
        s.letter_marker(X0 + 0.42, top + 0.50, 0.27, initial)
        s.text(X0 + 0.86, top + 0.38, name, size=9.4, bold=True)
        s.text(X0 + 0.86, top + 0.66, cost, size=6.8, color=MUTED)
        s.text(X1 - 0.14, top + 0.38, f"{val:.1f}", size=13.5, bold=True, ha="right")
        s.text(X1 - 0.14, top + 0.66, "公开得分", size=6.2, color=MUTED, ha="right")
        bar(s, X0 + 0.86, top + 0.92, X1 - 0.14 - (X0 + 0.86), 0.115, val / 100, GRAY)
        s.text(X0 + 0.86, top + 1.14, cap, size=6.3, color=MUTED)
        top += ch + 0.16

    foot = [
        "注：横轴为单任务成本的相对量级，不是统一价格；越靠左，单任务成本越低。V15 精准需做 50 题，",
        "按题数取在 1 条回答与 1,400 题之间的对数位置。纵轴为各方案公开指标定位：V7 / V15 快速 = 单条回答",
        "两倍以内（行级 7.3 万条）；V15 精准 = 判卷+文笔、抽 50 题两倍以内（93 个开源模型）；IKP = 两倍以内；",
        "其余方案：From Text to Source 为 6 档规模分类 F1，流行文本记忆为成对大小判断，NightVision 为 25% 误差",
        "折算 75 分。口径不同，不可直接横比。",
    ]
    for i, ln in enumerate(foot):
        s.text(X0, 12.60 + i * 0.20, ln, size=6.0, color=MUTED)
    s.save("log-v7-v15-pareto-mobile.png")


# ---------------------------------------------------------------- 图 6 · 精准度对比
def accuracy_mobile():
    H = 10.78
    s = Sheet(H)
    s.header("SIZEPRINT / INTERNAL ACCURACY REPORT", "FIG. A1 · V7 / V15 PRO · 2026.12.26",
             "V7 与 V15 Pro 精准度对比")
    s.text(X0, 1.04, "快速 = 只看文笔（贴回答）｜精准 = 判卷 + 文笔（做 50 题）", size=7.4, color=MUTED)

    y0 = 1.36
    ch = 1.78
    cards = [
        ("V7 · Flash", "只看文笔 · 行级 7.3 万条", 36.9, 2.69, ORANGE, "sz"),
        ("V15 Pro · 快速", "只看文笔 · 行级 7.3 万条", 38.44, 2.61, INK, "sz"),
    ]
    for name, sub, w2, med, name_c, kind in cards:
        s.rect(X0, y0, CW, ch, CARD, ec=INK, lw=0.9, z=1)
        s.sz_marker(X0 + 0.43, y0 + 0.52, 0.315, 0.26, 0.18)
        s.text(X0 + 0.88, y0 + 0.38, name, size=9.6, color=name_c, bold=True)
        s.text(X0 + 0.88, y0 + 0.66, sub, size=6.8, color=MUTED)
        s.text(X0 + 0.88, y0 + 1.08, "两倍以内命中率 ↑ 越高越好", size=6.6, color=MUTED)
        s.text(X0 + 0.88, y0 + 1.42, f"{w2:.1f}%", size=16.5, color=ORANGE, bold=True)
        s.text(X0 + 2.72, y0 + 1.08, "中位误差倍数 ↓ 越低越好", size=6.6, color=MUTED)
        s.text(X0 + 2.72, y0 + 1.42, f"{med:.2f}×", size=16.5, bold=True)
        y0 += ch + 0.16

    # 换尺子分隔
    dy = y0 + 0.20
    s.line(X0 + 0.05, dy, X1 - 0.05, dy, color=MUTED, lw=0.8, ls=(0, (3.5, 2.5)), z=3)
    s.text(W / 2, dy, "换尺子 ↓ 以下是模型级（做 50 题）", size=6.8, color=MUTED, ha="center")
    s.ax.texts[-1].set_bbox(dict(boxstyle="square,pad=0.35", facecolor=PAPER, edgecolor="none"))
    y0 = dy + 0.20

    # V15 Pro 精准卡
    ch3 = 4.05
    s.rect(X0, y0, CW, ch3, CARD, ec=ORANGE, lw=1.4, z=1)
    s.sz_marker(X0 + 0.43, y0 + 0.52, 0.315, 0.26, 0.18)
    s.text(X0 + 0.88, y0 + 0.38, "V15 Pro · 精准", size=9.6, bold=True)
    s.text(X0 + 0.88, y0 + 0.66, "判卷 + 文笔 · 模型级 50 题", size=6.8, color=MUTED)
    s.text(X0 + 0.88, y0 + 1.08, "两倍以内命中率 ↑ 越高越好", size=6.6, color=MUTED)
    s.text(X0 + 0.88, y0 + 1.44, "57.31%", size=17.5, color=ORANGE, bold=True)
    s.text(X0 + 2.72, y0 + 1.08, "中位误差倍数 ↓ 越低越好", size=6.6, color=MUTED)
    s.text(X0 + 2.72, y0 + 1.44, "1.81×", size=17.5, bold=True)

    rows = [
        ("判卷 F1", "96.2%", ORANGE, "精确率 96.7% · 召回率 95.7%"),
        ("判卷头", "65,702 参数", INK, "接在 V15 主干上，总共 2,064,527 参数"),
    ]
    rt = y0 + 1.82
    for lab, val, vc, sub in rows:
        s.line(X0 + 0.40, rt, X1 - 0.20, rt, color=INK, lw=0.6, alpha=0.25, z=4)
        s.text(X0 + 0.36, rt + 0.22, lab, size=7.0, color=MUTED)
        s.text(X1 - 0.20, rt + 0.22, val, size=11.5, color=vc, bold=True, ha="right")
        s.text(X0 + 0.36, rt + 0.46, sub, size=6.2, color=MUTED)
        rt += 0.66
    s.line(X0 + 0.40, rt, X1 - 0.20, rt, color=INK, lw=0.6, alpha=0.25, z=4)
    s.text(X0 + 0.36, rt + 0.22, "判卷头看三样", size=7.0, bold=True)
    s.text(X0 + 0.36, rt + 0.44, "V15 主干 160 维（文笔） + 答案重叠 5 维", size=6.3, color=MUTED)
    s.text(X0 + 0.36, rt + 0.63, "+ 字符 n-gram 65,536 维 → 线性头", size=6.3, color=MUTED)

    foot = [
        "口径：V7 与 V15 Pro 快速 = 行级，同一套 73,023 条验证回答 / 32 个模型；中位误差倍数 = 10^|log10 误差| 的中位数。",
        "V15 Pro 精准 = 模型级，IKP 93 个开源模型 × 1,311 题，每次抽 50 题、重复 200 次，按模型算是否落在 2 倍以内。",
        "注意：前两根柱子和第三根不是同一把尺子（行级 vs 模型级），57.31% 不能直接和 38.44% 相减。",
    ]
    for i, ln in enumerate(foot):
        s.text(X0, 10.08 + i * 0.20, ln, size=6.0, color=INK if i == 2 else MUTED)
    s.save("log-v7-v15-accuracy-mobile.png")


# ---------------------------------------------------------------- 图 7 · 训练对比
def train_mobile():
    H = 10.72
    s = Sheet(H)
    s.header("SIZEPRINT / INTERNAL TRAINING REPORT", "FIG. T1 · V7 vs V15 · 2026.12.26",
             "V7（Flash） vs V15（Pro）训练对比")
    s.text(X0, 1.04, "同一验证集：73,023 条回答 / 32 个模型", size=7.4, color=MUTED)
    s.text(X0, 1.26, "V7 取验证集最好的一轮（epoch 7）· V15 为 epoch 1 末权重", size=7.4, color=MUTED)

    y0 = 1.56
    metrics = [
        ("平均误差 MAE（log10）", "↓ 越低越好", 0.5196, 0.5070, "%.4f"),
        ("两倍以内命中率", "↑ 越高越好", 36.88, 38.44, "%.1f%%"),
        ("中位误差倍数", "↓ 越低越好", 2.69, 2.61, "%.2f×"),
    ]
    ch = 1.36
    for title, hint, v7, v15, fmt in metrics:
        s.rect(X0, y0, CW, ch, CARD, ec=INK, lw=0.9, z=1)
        s.text(X0 + 0.20, y0 + 0.26, title, size=7.8, bold=True)
        s.text(X1 - 0.16, y0 + 0.26, hint, size=6.7, color=MUTED, ha="right")
        mx = max(v7, v15) * 1.18
        bx0, bw = X0 + 1.06, 2.42
        for row, (lab, val, c) in enumerate([("V7 · Flash", v7, GRAY), ("V15 · Pro", v15, ORANGE)]):
            bt = y0 + 0.62 + row * 0.42
            s.text(X0 + 0.20, bt + 0.09, lab, size=6.8, color=INK if row else MUTED,
                   bold=bool(row))
            bar(s, bx0, bt, bw, 0.17, val / mx, c)
            s.text(X1 - 0.16, bt + 0.09, fmt % val, size=9.4, color=INK if row else MUTED,
                   bold=True, ha="right")
        y0 += ch + 0.14

    # 训练配置与成本
    y0 += 0.12
    th = 3.06
    s.rect(X0, y0, CW, th, CARD, ec=INK, lw=0.9, z=1)
    s.text(X0 + 0.20, y0 + 0.26, "训练配置与成本", size=7.8, bold=True)
    c1, c2, c3 = X0 + 0.22, X0 + 2.25, X0 + 3.55
    hy = y0 + 0.64
    s.text(c2, hy, "V7 · Flash", size=6.8, color=MUTED, bold=True, ha="center")
    s.text(c3, hy, "V15 · Pro", size=6.8, color=ORANGE, bold=True, ha="center")
    s.line(X0 + 0.16, hy + 0.14, X1 - 0.16, hy + 0.14, color=INK, lw=0.7, alpha=0.45, z=4)
    rows = [
        ("参数量", "1,986,983", "1,998,825"),
        ("训练轮数", "10 epoch", "1 epoch"),
        ("batch size", "128", "48"),
        ("每轮耗时", "≈ 104 s", "303 s"),
        ("总训练耗时", "1,041 s", "303 s"),
        ("训练样本", "664,340", "301,419"),
    ]
    ry = hy + 0.38
    for i, (name, a, b) in enumerate(rows):
        s.text(X0 + 0.22, ry, name, size=6.7, color=INK)
        s.text(c2, ry, a, size=7.0, ha="center")
        s.text(c3, ry, b, size=7.0, color=ORANGE, bold=True, ha="center")
        if i < len(rows) - 1:
            s.line(X0 + 0.16, ry + 0.15, X1 - 0.16, ry + 0.15, color=INK, lw=0.5, alpha=0.12, z=4)
        ry += 0.305
    s.text(X0 + 0.22, y0 + th - 0.17,
           "注：V15 另有判卷头 65,702 参数（合计 2,064,527），表内只比称重主干",
           size=5.8, color=MUTED)

    foot = [
        "口径：同一套 73,023 条验证回答 / 32 个模型（按模型留出）。MAE = log10 空间平均绝对误差；",
        "中位误差倍数 = 10^|误差| 的中位数。分档样本量 448 / 199 / 6,893 / 10,165 / 8,228 / 10,519 /",
        "15,147 / 10,289 / 827 / 6,715 / 3,282 / 311。数据：checkpoints_tune_hub3/eval_val.json ·",
        "_runs/v15_c_combo_e1/eval_best.json · 两者的 val_predictions.parquet · V7 train.log",
    ]
    for i, ln in enumerate(foot):
        s.text(X0, 9.64 + i * 0.20, ln, size=6.0, color=MUTED)
    s.save("log-v7-v15-train-mobile.png")


if __name__ == "__main__":
    pareto_mobile()
    accuracy_mobile()
    train_mobile()