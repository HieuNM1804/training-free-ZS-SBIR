"""Figures from the stored attention fractions and matched AP deltas."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.sketch_contrast_transport.verify import DIR, SPLITS, effect

INK, PHOTO, FAINT, DARK = "#0A7471", "#CD5128", "#95A6B8", "#243E5B"


def figure():
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.4), sharey="row")
    for col, s in enumerate(SPLITS[:2]):
        top, bottom = axes[:, col]
        blocks = np.arange(1, 9)
        with np.load(DIR/f"energy-{s}.npz") as a:
            q, g = a["sketch"], a["photo"][a["source_id"]]
            for data, color, role in ((q, INK, "Sketch"), (g, PHOTO, "Source photo")):
                for k, style, label in ((1, "-", "all tokens"), (2, "--", "self only")):
                    y = 100*data[:, :, k].mean(0, dtype=float)
                    top.plot(blocks, y, color=color, ls=style, lw=1.9, marker="o" if k == 1 else None,
                             markersize=4, label=f"{role}, {label}")
        top.set_xticks(blocks)
        top.set_ylim(0, 70)
        top.set_title(f"Sketchy Ext-{col+1}", fontweight="bold", loc="left", pad=10)
        top.set_xlabel("Block")
        with np.load(DIR/f"single-pilot-{s}.npz") as b:
            for key, label, color, shape in (("reflect", "Reverse contrast", PHOTO, "D"),
                                             ("drop", "Remove contrast", INK, "o"),
                                             ("shrink", "Match retained energy", DARK, "v"),
                                             ("permuted", "Permuted map", FAINT, "s")):
                delta = [b[key+str(i)+"_visual"][:, 0]-b["native_visual"][:, 0] for i in blocks]
                y = [effect(d, b["class_id"])[0] for d in delta]
                bottom.plot(blocks, y, lw=1.6, color=color, marker=shape, markersize=4, label=label)
        bottom.set_ylim(-18, 1.3)
        bottom.set_yticks([-16, -12, -8, -4, 0])
        bottom.set_xticks(blocks)
        bottom.set_xlabel("Block of the single intervention")
    for a in axes.flat:
        a.spines[["left", "right", "top"]].set_visible(False)
        a.spines["bottom"].set_color("#BFCAD4")
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=.25)
        a.tick_params(axis="y", length=0)
    for row, text in enumerate(("Energy in the contrast (%)", "Visual mAP change (points)")):
        axes[row, 0].set_ylabel(text)
        axes[row, 0].legend(ncol=4, fontsize=9, frameon=False, loc="upper center",
                            bbox_to_anchor=(1.09, 1.34 if row == 0 else 1.2))
    fig.subplots_adjust(top=.875, bottom=.09, hspace=.51, wspace=.15, left=.085, right=.97)
    fig.savefig(DIR.parent/"contrast.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
