"""Plot published paired estimates and their class-bootstrap intervals from the audited tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2] / "docs/results/depiction-uncertainty"


def plot():
    diagnostics = json.loads((ROOT / "diagnostics.json").read_bytes())
    with (ROOT / "comparison.csv").open(encoding="utf8") as f:
        table = {r["arm"]: r for r in csv.DictReader(f) if r["study"] == "photo-intervention"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.55), width_ratios=(1, 1.45))
    colors = ("#14634f", "#a94d15")
    for i, (split, col) in enumerate((("sketchy_1", "ext1_map"), ("sketchy_2", "ext2_map200"))):
        dx = (-.12, .12)[i]
        target = diagnostics["depiction-uncertainty/targets-" + split]
        observed = target["summary"]["patch_rank_after_length"] - target["summary"]["wrong_rank_after_length"]
        low, high = target["paired_95ci"]["patch_rank_after_length_minus_wrong_rank_after_length"]
        left.errorbar(observed, 1 - i, xerr=[[observed - low], [high - observed]], fmt="o",
                      color=colors[i], capsize=4, lw=2)
        left.text(observed, 1 - i + .19, f"{observed:.3f}".replace(".", ","), ha="center", fontsize=9)
        photos = diagnostics["depiction-uncertainty/photo-intervention-" + split]
        for j, key in enumerate(("original_words/source_photo", "original_words/other_instance_photo")):
            gain = float(table[key][col]) - float(table["original_words/query"][col])
            lo, hi = photos["paired_95ci"][key]
            right.errorbar(gain, 1 - j + dx, xerr=[[gain - lo], [hi - gain]], fmt="o",
                           color=colors[i], capsize=4, lw=2, label=f"Ext-{i + 1}" if j == 0 else None)
    left.set_title("Dự báo cặp từ dễ đổi điểm", loc="left", weight="bold", fontsize=11)
    left.set_yticks([1, 0], ["Ext-1", "Ext-2"])
    left.set_ylim(-.6, 1.65)
    left.set_xlim(0, .40)
    left.set_xlabel("Chênh lệch tương quan hạng\nso với tráo tọa độ patch")
    right.set_title("Thay vector sketch bằng vector photo", loc="left", weight="bold", fontsize=11)
    right.set_yticks([1, 0], ["Photo nguồn", "Photo khác\ncùng lớp"])
    right.set_ylim(-.6, 1.65)
    right.set_xlim(0, 12.1)
    right.set_xlabel("Chênh lệch mAP (điểm phần trăm)")
    right.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    for axis in (left, right):
        axis.grid(axis="x", color="#d9dfdd", linewidth=.65)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.074, right=.975, bottom=.29, top=.88, wspace=.55)
    fig.text(.074, .035, "Khoảng tin cậy 95% bootstrap theo lớp. Phép thay photo sử dụng thông tin ghép cặp hoặc nhãn thật.",
             fontsize=8, color="#44534e")
    fig.savefig(ROOT / "redraw-diagnostics.pdf", bbox_inches="tight", metadata={"Title": "Chẩn đoán CLIP trên Sketchy"})
    plt.close(fig)


if __name__ == "__main__":
    plot()
