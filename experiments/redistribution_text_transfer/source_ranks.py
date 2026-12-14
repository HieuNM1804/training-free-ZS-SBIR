"""Source retrieval changes by rank. This audit never ranks photos or fits a scoring rule."""

import sys

import numpy as np

from experiments.redistribution_text_transfer.overlap import load_data, DIR, SPLITS, effect

CASES = (("b1", "combined_static", "Bản khóa so với B1", "#a44627"),
         ("b1", "b1_overlap", "B1 × W so với B1", "#9373b7"),
         ("cls_redistributed", "cls_static", "Đổi query sau AR trên CLS", "#007971"),
         ("combined_conditional", "combined_static", "Đổi query sau AR trong bản kết hợp", "#255797"))
PLOT = DIR.parent / "within-rank.png"


def ranks(x, n):
    # A half tie counts half a unit both within and outside the class.
    u = (x[:, 6]-1)/(n-1)
    np.testing.assert_allclose(u, 1-x[:, 5], atol=1e-7)
    assert np.all((u >= 0) & (u <= 1))
    assert np.all(x[:, 7] >= x[:, 6])
    # 0 is outside the within-class top 10, 1 is inside only within class,
    # 2 is in the full top 10. Follow the original diagnostic's midrank < 11.
    state = (x[:, 6]<11).astype(int)+(x[:, 7]<11).astype(int)
    return u, state, x[:, 7]-x[:, 6]


def cdf(sample, t):
    return np.searchsorted(np.sort(sample), t, side="right")/len(sample)


def statistics():
    charts = []
    for split in SPLITS[:2]:
        labels, _, n, data, _, _ = load_data(split)
        gid = np.unique(labels, return_inverse=True)[1]
        lines = []
        for a, b, desc, color in CASES:
            x, i, e = ranks(data[a], n)
            y, j, f = ranks(data[b], n)
            shifts = np.bincount(3*i+j, minlength=9).reshape(3, 3)
            assert shifts.sum() == len(n)
            net = shifts[:, 2].sum()-shifts[2].sum()
            assert net == sum(j == 2)-sum(i == 2)
            t = np.unique(np.r_[0., x, y, 1.])
            change = cdf(y, t)-cdf(x, t)
            area = change[:-1] @ np.diff(t)
            np.testing.assert_allclose(area, np.mean(x-y), atol=1e-13)
            cutoff = .1
            start = np.maximum(cutoff-y, 0)-np.maximum(cutoff-x, 0)
            print(split, a, b, "change within", effect(x-y, gid), "first tenth area", effect(start, gid),
                  "other classes ahead", effect(f-e, gid, 1), "net top 10", net, "states", shifts.tolist())
            lines.append((100*t, 100*change, desc, color))
        charts.append(charts_for_split(lines))
    return charts


def charts_for_split(lines):
    # Check the empirical curve at every observed threshold, including both endpoints.
    for t, change, _, _ in lines:
        assert t[0] == 0 and t[-1] == 100 and np.all(np.diff(t) > 0)
        assert change[-1] == 0
    return lines


def draw(charts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7), sharey=True)
    fig.subplots_adjust(left=.068, right=.974, top=.753, bottom=.253, wspace=.115)
    fig.text(.065, .929, "Ảnh mẫu đứng ở đâu khi chỉ so với photo cùng lớp?",
             fontsize=17, color="#172a41", fontweight="bold")
    fig.text(.065, .868, "Thay đổi tỷ lệ sketch tìm thấy ảnh mẫu trong phần đầu bảng xếp hạng (điểm phần trăm)",
             fontsize=11.5, color="#44566b")
    for ax, rows, label in zip(axes, charts, ("Ext-1   ·   14.179 sketch", "Ext-2   ·   12.694 sketch"), strict=True):
        ax.set_title(label, loc="left", fontsize=12, color="#263e52", fontweight="bold", pad=12)
        ax.set_ylim(-6, 4.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([-6, -4, -2, 0, 2, 4])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.tick_params(length=0, pad=6, colors="#42586c")
        ax.grid(axis="y", color="#dce3e9", lw=.75)
        ax.axhline(0, color="#637989", lw=1)
        for index, (t, change, desc, color) in enumerate(rows):
            ax.step(t, change, where="post", color=color, label=desc, lw=1.65 if index%2 == 0 else 1.25)
    fig.text(.52, .158, "Tỷ lệ photo cùng lớp được xét từ hạng đầu", ha="center", color="#3b5166")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, fontsize=10.5, columnspacing=3, bbox_to_anchor=(.52, .004))
    fig.savefig(PLOT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    charts = statistics()
    if sys.argv[1:] == ["--plot"]:
        draw(charts)
    else:
        assert not sys.argv[1:] and PLOT.exists()
    print("Verified within-class rank curves and full-gallery transitions.")
