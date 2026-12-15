"""Render class bootstrap intervals for adjacent interventions on the same four matches."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.residual_word_evidence.verify_exchange import DIR, FIELDS, SPLITS, summary_ci

DARK = "#18374a"
COLORS = ("#007675", "#b14619")
STEPS = ((3, 2), (4, 3), (6, 4), (8, 6), (8, 2))
LABELS = ("Gỡ từ mạnh nhất", "Chuẩn hóa lại", "Trừ mức trùng ngẫu nhiên",
          "Loại hai hướng prompt", "Tổng thay đổi")


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.25))
    fig.subplots_adjust(left=.215, right=.978, top=.755, bottom=.195, wspace=.17)
    fig.text(.026, .921, "Điều gì giúp phân biệt hai photo cùng lớp?", fontsize=17,
             fontweight="bold", color=DARK)
    fig.text(.026, .853, "Cùng một từ đóng góp nhiều nhất ở cả bốn cặp  ·  Chênh lệch theo điểm phần trăm",
             fontsize=11, color=DARK)
    for index, (ax, title) in enumerate(zip(axes, ("Ghép một đối một", "Từng sketch tự chọn"), strict=True)):
        for j, split in enumerate(SPLITS[:2]):
            with np.load(DIR/f"exchange-full-{split}.npz") as data:
                a = data["exchange"][:, 0, 0]
                v = a[:, 1:].reshape(len(a), len(FIELDS), -1)[:, :, index+1]
            change = [summary_ci(v[:, after]-v[:, before], a[:, 0]) for after, before in STEPS]
            avg, lo, hi = np.array(change).T
            np.testing.assert_allclose(avg[:4].sum(), avg[4], atol=4e-6)
            loc = np.arange(4, -1, -1)+.142*(1-2*j)
            ax.errorbar(avg, loc, xerr=[avg-lo, hi-avg], fmt="o" if not j else "s", capsize=3,
                        lw=1.65, markersize=5.5, color=COLORS[j], label=f"Ext-{j+1}", zorder=3)
            for y, mean, upper in zip(loc, avg, hi, strict=True):
                ax.text(upper+.17, y, f"{mean:+.2f}".replace(".", ","), ha="left", va="center",
                        fontsize=9, color=COLORS[j], fontweight="bold" if y<.4 else "normal")
        ax.axhspan(-.51, .51, color="#eef4f7", zorder=0)
        ax.axvline(0, color=DARK, alpha=.7, lw=1)
        ax.set_title(title, color=DARK, fontweight="bold", fontsize=12, pad=10)
        ax.set_yticks([4, 3, 2, 1, 0], LABELS if index==0 else [""]*5)
        ax.set_xlim((-2.4, 5.05) if index==0 else (-2.4, 9.4))
        ax.set_ylim(-.56, 4.53)
        ax.set_xticks([-2, 0, 2, 4] if index==0 else [-2, 0, 2, 4, 6, 8])
        ax.tick_params(length=0, pad=7, colors=DARK, labelsize=10)
        ax.grid(axis="x", color="#d9e1e6", lw=.75, zorder=1)
        ax.spines[:].set_visible(False)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.979, .965), ncol=2, frameon=False)
    fig.text(.026, .055, "Khoảng 95% lấy mẫu lại theo lớp. Bốn dòng đầu đo thay đổi so với bước liền trước. Mốc ban đầu dùng đủ 601 từ.",
             color=DARK, fontsize=10)
    fig.savefig(DIR.parent/"exchange.png", dpi=146, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure()
