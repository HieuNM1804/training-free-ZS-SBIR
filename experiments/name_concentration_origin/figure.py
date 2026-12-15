"""Plot paired concentration gaps and changes in the rank of the photo-only control."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.name_concentration_origin.verify import DIR, SPLITS

COLORS = ("#153950", "#087c78", "#ac4910", "#6950a1")
METRICS = ("Tổng", "Độ trải", "Khoảng cách hai từ đầu", "Phần còn lại")


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.subplots_adjust(left=.071, right=.975, top=.73, bottom=.255, wspace=.23)
    fig.text(.034, .914, "Điều gì làm thay đổi độ tập trung của phân bố từ?", fontsize=16,
             fontweight="bold", color=COLORS[0])
    names = ("Sketch trừ photo nguồn, CLS gốc", "Đối thủ mạnh trừ toàn bộ cùng lớp")
    for j, name in enumerate(names):
        ax = axes[j]
        ax.set_title(name, pad=14, color=COLORS[0], fontweight="bold", fontsize=12)
        ax.set_ylabel(("Chênh lệch hệ số A × 100", "Chênh lệch tỷ lệ thắng U (điểm %)")[j],
                      fontsize=10, color=COLORS[0])
        for i, split in enumerate(SPLITS[:2]):
            with np.load(DIR/f"factors-full-{split}.npz") as z:
                v = z["selected"][z["valid"]]
                raw = (z["paired"][:, 0, 0], v[:, 3, 1]-v[:, 0, 1])[j]
            values = raw.mean(0)*100
            np.testing.assert_allclose(values[0], values[1:].sum(), atol=1e-7)
            for k, (color, number) in enumerate(zip(COLORS, values, strict=True)):
                x = i+(k-1.5)*.203
                ax.bar(x, number, color=color, width=.177, label=METRICS[k] if not i else None)
                ax.annotate(f"{number:+.2f}".replace(".", ","), xy=(x, number),
                            xytext=(0, 5 if number>=0 else -5), textcoords="offset points",
                            ha="center", va="bottom" if number>=0 else "top", color=color,
                            fontsize=9, fontweight="bold")
        ax.grid(axis="y", color="#dce5ea", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=10, colors=COLORS[0], pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xticks([0, 1], ["Ext-1", "Ext-2"])
        ax.margins(y=.19)
        ax.axhline(0., color=COLORS[0], linewidth=1.)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.51, .213), ncol=4, frameon=False)
    fig.text(.034, .047, "A lớn khi xác suất trải đều. U chỉ xếp hạng theo photo. Hai đồ thị đo hai đại lượng khác nhau, không phải mAP.",
             fontsize=10, color=COLORS[0])
    fig.savefig(DIR.parent/"factors.png", dpi=148, facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
