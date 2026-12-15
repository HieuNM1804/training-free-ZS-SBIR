"""Display the same-layer preference and concentration readouts from saved class summaries."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.photo_preference_depth.verify import DIR, SPLITS


INK, GREEN, GOLD, GRAY = "#143d54", "#087f73", "#b45b12", "#526879"


def plot():
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.25), sharex=True, sharey="row")
    fig.subplots_adjust(left=.088, bottom=.165, right=.971, top=.804, hspace=.34, wspace=.07)
    fig.text(.052, .931, "Những photo được chọn nhiều lần xuất hiện từ đâu?", fontsize=17,
             fontweight="bold", color=INK)
    fig.text(.052, .884, "CLIP ViT-B/32   •   Top 10 trong lớp   •   Hai bản vẽ phải có photo nguồn khác nhau",
             fontsize=11, color=GRAY)
    for j, split in enumerate(SPLITS[:2]):
        with np.load(DIR/f"depth-{split}.npz") as d:
            q = np.bincount(d["class_id"])
            r = np.average(d["history"][..., 4], axis=0, weights=d["pairs"])
            exp = np.average(d["exposure"][..., 0], axis=0, weights=q)
        a, b = axes[:, j]
        a.set_title(f"Sketchy Ext-{j+1}", pad=9, fontweight="bold", color=INK, fontsize=12)
        for ax, rows, names in ((a, r.T, ("Cả hai", "Chỉ photo", "Chỉ sketch")),
                                (b, exp[[3, 1, 2]], ("WG", "W", "G"))):
            for i, (values, name, color) in enumerate(zip(rows, names, (INK, GOLD, GREEN), strict=True)):
                ax.plot(np.arange(25), values, label=name, color=color, linewidth=2 if i else 2.5,
                        marker=("o", "s", "^")[i], ms=3.7, linestyle=("-", "--", "-.")[i])
            ax.axhline(0, color=GRAY, lw=.85)
            ax.axvspan(20, 24.35, color="#dde6ed", alpha=.5, zorder=-1)
            ax.grid(axis="y", color="#dfe7ec", linewidth=.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5, colors=GRAY, labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_xticks(range(0, 25, 2), ["Vào", *range(1, 13)])
            ax.set_xlim(-.35, 24.35)
            ax.legend(loc="upper left", fontsize=9.5, ncol=3,
                      frameon=False, columnspacing=1.2, handletextpad=.5, borderaxespad=.10)
            ax.margins(y=.22)
        b.set_xlabel("Block   ·   Attention ở giữa hai vạch, MLP tại vạch", color=GRAY, labelpad=9)
    axes[0, 0].set_ylabel("R với WG ở đầu ra", color=INK, labelpad=10)
    axes[1, 0].set_ylabel("A nhóm đã chọn trừ cả lớp", color=INK, labelpad=10)
    fig.text(.053, .044, "Trên   Đổi độ sâu khi chấm cosine.   Dưới   Giữ danh sách photo, thay độ sâu khi đo A.   Vùng tô là hai block cuối.",
             fontsize=10.4, color=INK)
    fig.savefig(DIR.parent/"depth.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
