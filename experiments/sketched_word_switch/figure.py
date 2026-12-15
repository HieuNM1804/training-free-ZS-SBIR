"""Plot localization and the ability to recover which word contrast went with each photo."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.sketched_word_switch.verify import DIR, SPLITS
from experiments.sketched_word_switch.sensitivity import estimate

INK, BLUE, GOLD, GRAY = "#14364e", "#007f78", "#ad4d19", "#50677a"


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1))
    fig.subplots_adjust(top=.72, bottom=.226, left=.17, right=.968, wspace=.18)
    fig.text(.04, .905, "Khớp đúng vùng có đủ để nhận ra đúng cặp từ?", color=INK, fontsize=17, weight="bold")
    fig.text(.04, .835, "Những photo đổi từ ở block cuối   •   Hai bản vẽ khác nguồn cùng lớp   •   Khoảng 95% theo lớp",
             color=GRAY, fontsize=10.5)
    for j, split in enumerate(SPLITS[:2]):
        with np.load(DIR/f"spatial-{split}.npz") as a:
            use = a["levels"][a["source_id"], -1]==1
            gap = a["comparisons"][use, 0]-a["comparisons"][use, 1]
            group = a["class_id"][use]
            swap = a["swap"][use]
        values = (np.array([estimate(gap[:, k], group, np.ones(len(group))) for k in (2, 4, 6)]),
                  np.array([estimate(100*s[:, 3], group, s[:, 5]) for s in swap.transpose(1, 0, 2)]))
        col = (BLUE, GOLD)[j]
        y = 2-np.arange(3)+(.105 if j==0 else -.105)
        for ax, data in zip(axes, values, strict=True):
            mean, low, high = data.T
            ax.errorbar(mean, y, xerr=np.stack([mean-low, high-mean]), fmt=("o", "s")[j],
                        mfc=col, color=col, label=f"Ext-{j+1}", ms=6, lw=1.7, capsize=3.5)
            for k, v in enumerate(mean):
                label = (f"{v:.3f}" if ax==axes[0] else f"{v:.2f}%").replace(".", ",")
                ax.annotate(label, (high[k], y[k]), xytext=(7, 0), textcoords="offset points",
                            va="center", color=col, fontsize=9.5)
    for i, ax in enumerate(axes):
        ax.set_ylim(-.45, 2.45)
        ax.set_xlim(*((-.09, 1.62) if i==0 else (47, 64)))
        ax.set_title(("Lợi thế khớp vị trí", "Ghép đúng cặp từ với photo (%)")[i], pad=11,
                     fontsize=12, weight="bold", color=INK)
        ax.set_yticks([2, 1, 0], ["Ngoài mặt phẳng", "Trừ bản đồ vị trí", "Giữ thêm các tích\nvô hướng patch"] if i==0 else [])
        ax.axvline((0, 50)[i], color=GRAY, lw=1.1, linestyle="--")
        ax.grid(axis="x", color="#dce6ef")
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=10, length=0, colors=GRAY, pad=7)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False, loc="lower left",
               bbox_to_anchor=(.03, .02))
    fig.text(.28, .067, "Mốc đứt nét biểu thị hiệu bằng 0 ở bên trái và ghép ngẫu nhiên ở bên phải.",
             color=GRAY, fontsize=10.4)
    fig.savefig(DIR.parent/"specificity.png", dpi=143, facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
