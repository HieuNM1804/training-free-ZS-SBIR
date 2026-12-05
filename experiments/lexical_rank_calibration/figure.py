"""Plot the measured architectural interventions from the audited Kaggle archive."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(directory):
    with (directory / "comparison.csv").open(encoding="utf-8") as f:
        results = {(r["study"], r["arm"]): r for r in csv.DictReader(f)}
    panels = [
        ("Full Sketchy splits", "block", [("observed", "Original sketch"),
          ("source/carrier", "CLS carrier from source photo"), ("source/patch", "Patch message from source photo"),
          ("wrong_photo/patch", "Patch message from wrong-class photo")]),
        ("Class-balanced pilot", "head-pilot", [("observed", "Original sketch"),
          ("source/attention", "Attention weights from source photo"), ("source/values", "Patch values from source photo"),
          ("source/head_length", "Head vector lengths from source photo"), ("source/head_direction", "Head vector directions from source photo")])]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.8), layout="constrained")
    for ax, (title, study, cells) in zip(axes, panels, strict=True):
        y = np.arange(len(cells))
        for n, offset, color, label in (("ext1_map", -.15, "#244e78", "Ext-1, mAP@all"),
                                        ("ext2_map200", .15, "#b34e2a", "Ext-2, mAP@200")):
            values = [float(results[study, key][n]) for key, _ in cells]
            ax.scatter(values, y+offset, s=35, color=color, label=label, zorder=3)
            for i, x in enumerate(values):
                ax.text(x + 2.0, i + offset, f"{x:.1f}", va="center", fontsize=7.5, color=color)
        ax.set(yticks=y, yticklabels=[v for _, v in cells], xlabel="mAP (%)", xlim=(0, 104))
        ax.set_ylim(len(cells)-.45, -.55)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, -.35), ncol=2, frameon=False)
    fig.savefig(directory / "last-block-interventions.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).resolve().parents[2] / "docs/results/lexical-rank-calibration")
