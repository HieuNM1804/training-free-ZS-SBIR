"""Show nested direction controls and their distinct downstream AP test."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.contrast_query_constraint.verify import DIR, SPLITS, effect
from experiments.contrast_query_constraint.verify_factors import BITS, split_effect

INK, TEAL, SAND, GRAY = "#173B53", "#067875", "#B24224", "#566B7A"


def fmt(x):
    return f"{x:+.2f}".replace(".", ",")


def figure():
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.9))
    fig.subplots_adjust(left=.22, right=.94, top=.88, bottom=.135, hspace=.75)
    fig.text(.045, .936, "01    Chênh lệch sketch và photo mẫu trên toàn bộ Sketchy", color=INK,
             weight="bold", fontsize=14)
    fig.text(.045, .488, "02    Phần đóng góp vào mAP thị giác trên mẫu thử", color=INK,
             weight="bold", fontsize=14)
    estimates = []
    for j, s in enumerate(SPLITS[:2]):
        with np.load(DIR/f"quadrature-{s}.npz") as a, np.load(DIR/f"reference-{s}.npz") as b:
            paired = lambda t, k: (t["sketch"][:, k]-t["photo"][t["source_id"], k]).mean()*100
            values = np.array([paired(a, 3), paired(b, 1), paired(b, 0)])
            start = 0.
            for k, (x, color) in enumerate(zip(np.diff(np.r_[0, values]), (INK, TEAL, SAND), strict=True)):
                label = ("Hướng ngẫu nhiên", "Đổi sang hướng seen", "Đổi sang hướng của ảnh")[k]
                top.barh(1-j, x, left=start, color=color, height=.55, label=label if not j else None)
                top.text(start+x/2, 1-j, fmt(x)[1:], va="center", ha="center", weight="bold",
                         color="white", fontsize=9 if k==2 else 11)
                start += x
            top.text(start+.42, 1-j, f"{start:.2f}".replace(".", ","), va="center", weight="bold", color=INK)
        with np.load(DIR/f"factors-pilot-{s}.npz") as a:
            table = {key: a[key+"_visual"][:, [0, 5]].astype(float) for key in BITS}
            estimates.append(np.array([effect(x[:, 0], a["class_id"])[:3] for x in split_effect(table)]))
    top.set_yticks([1, 0], ["Ext-1", "Ext-2"])
    top.set_xlim(0, 37)
    top.set_xlabel("Chênh lệch tỉ lệ năng lượng logit dọc hướng đầu vào (điểm phần trăm)", color=GRAY)
    top.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=3, frameon=False, fontsize=9)
    bottom.axvline(0, ls="--", lw=1.1, color=GRAY)
    for j, (rows, color, marker) in enumerate(zip(estimates, (TEAL, SAND), ("o", "D"), strict=True)):
        y = np.arange(4)[::-1]+(.15 if not j else -.15)
        m, lo, hi = rows.T
        bottom.errorbar(m, y, xerr=(m-lo, hi-m), color=color, fmt=marker, markersize=5, lw=1.5, capsize=3,
                        label=f"Ext-{j+1}")
        for yy, val, stop in zip(y, m, hi, strict=True):
            bottom.text(stop+.04*np.ptp(rows), yy, fmt(val), va="center", fontsize=9, color=color)
    bottom.set_yticks(np.arange(4)[::-1], ["Chung, dọc u", "Chung, vuông góc u", "Riêng, dọc u", "Riêng, vuông góc u"])
    bottom.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
    bottom.margins(x=.19, y=.1)
    bottom.set_xlabel("Thay đổi AP trung bình (điểm), khoảng 95% theo lớp", color=GRAY)
    bottom.xaxis.set_major_formatter(lambda x, pos: f"{x:.1f}".replace(".", ","))
    for a in (top, bottom):
        a.spines[:].set_visible(False)
        a.grid(axis="x", alpha=.18)
        a.set_axisbelow(True)
        a.tick_params(length=0, colors=INK, pad=6)
    fig.text(.045, .027, "u là hướng tính từ 49 hệ số chuẩn hóa của chính ảnh. Phần dưới lấy trung bình 24 thứ tự can thiệp.",
             fontsize=9, color=GRAY)
    fig.savefig(DIR.parent/"directions.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    figure()
