"""Render the paired class effects in the archived experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT/"docs/results/patch-input-domain"
INK, MUTED, GRID = "#12273a", "#42586c", "#dae2ea"
BLUE, ORANGE = "#0a7080", "#ad451e"


def read(folder, name):
    return json.loads((folder/"results"/name).read_bytes())


def plot():
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":MUTED, "ytick.color":MUTED, "font.size":10, "axes.axisbelow":True,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                         "axes.spines.bottom":False, "xtick.major.size":0, "ytick.major.size":0})
    fig = plt.figure(figsize=(13.6, 6.1), facecolor="white")
    fig.text(.052, .927, "Tín hiệu miền ở đầu vào và ảnh hưởng đến thứ hạng", fontsize=19, weight="bold")
    fig.text(.052, .868, "CLIP ViT-B/32 đóng băng     /     Mỗi điểm ở A và B biểu diễn một lớp Sketchy",
             fontsize=11, color=MUTED)
    a, b, c = [fig.add_axes([x, .215, width, .49]) for x, width in ((.073,.232), (.411,.24), (.767,.196))]
    for ax in (a, b, c):
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.tick_params(pad=7)
    for title, ax in (("A   Thành phần đồng đều (%)", a), ("B   Mức ưu tiên photo", b), ("C   Năng lượng chung (%)", c)):
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=29)
    for ax, low, high, desc in ((a, 0, 85, "Tỷ phần trên sketch"), (b, -.4, .625, "Tương quan với B1")):
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.plot([low, high], [low, high], color="#8195a9", lw=1, ls=(0,(4,3)))
        ax.set_ylabel(desc, labelpad=7)
    a.set_xlabel("Tỷ phần trên photo mẫu", labelpad=10)
    b.set_xlabel("Tương quan với CLIP ảnh–ảnh", labelpad=10)
    b.set_xticks([-.4,-.2,0,.2,.4,.6])
    a.set_xticks([0,20,40,60,80])
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=.8)
    for i, col in enumerate((BLUE, ORANGE)):
        split = f"sketchy_{i+1}"
        meta = read(FIG, f"input-{split}.json")
        with np.load(FIG/"results"/f"input-{split}.npz") as raw:
            j = meta["sensory"].index("constant_share")
            x, y = [raw[k+"_sensory"][:, j]*100 for k in ("source", "sketch")]
            fmt = dict(c=col, marker="o" if i == 0 else "^", s=36, alpha=.84, edgecolors="white",linewidth=.55)
            a.scatter(x, y, **fmt, label=f"Sketchy Ext-{i+1}")
            b.scatter(raw["native_corr"][:,j], raw["b1_corr"][:,j], **fmt)
        anova = read(FIG.parent/"paired-domain-geometry", f"anova-{split}.json")["results"]
        fraction = [100*anova[k]["common"]/anova[k]["total"] for k in ("visual", "patch", "b1")]
        bars = c.bar(np.arange(3)+.18*(2*i-1), fraction, color=col, width=.33)
        for bar, value in zip(bars, fraction, strict=True):
            c.text(bar.get_x()+bar.get_width()/2, value+1.5, f"{value:.1f}".replace(".",","),
                   ha="center", fontsize=9, color=col, weight="bold")
    c.set_ylim(0,90)
    c.set_xticks(range(3), ["CLS", "Patch", "B1"])
    c.set_yticks([0,20,40,60,80])
    fig.legend(*a.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.042,.014),
               frameon=False, ncol=2, fontsize=10, handletextpad=.35)
    fig.text(.375,.05, "Đường đứt nét biểu thị hai giá trị bằng nhau. Hai split có bốn lớp chung.",
             fontsize=9.5, color=MUTED)
    fig.savefig(FIG/"domain-effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
