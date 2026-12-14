"""Reproduce the two diagnostic plots from checked summary data only."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.photo_context_origin.verify import DIR, SPLITS, read

COLORS = ("#17365D", "#127E72", "#D05833", "#7665A3")


def plot():
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.9), sharey=True)
    for col, s in enumerate(SPLITS[:2]):
        relay, broadcast, stack = (read(DIR/f"{k}-{s}.json")["results"] for k in ("relay", "broadcast", "stack"))
        top, bottom = axes[:, col]
        items = ((relay, "both", "Original"), (relay, "mean", "Image mean"),
                 (relay, "parallel", "No message"), (broadcast, "fixed", "Seen mean"))
        x = np.arange(1, 9)
        for (r, key, label), c, shape in zip(items, COLORS, ("o", "s", "v", "D"), strict=True):
            y = np.array([r[key+str(i)]["means"][3]*100 for i in x])
            top.plot(x, y, lw=1.55, color=c, label=label, marker=shape, markersize=4)
        top.set_xticks(x)
        top.set_xlabel("Block of the single intervention")
        top.set_title(f"Sketchy Ext-{col+1}", fontweight="bold", loc="left", pad=11)
        for (first, second, label), c in zip((("neither", "indirect", "No direct message"),
                                               ("parallel", "both", "Direct message")), COLORS[2::-2], strict=True):
            y = [stack[key]["means"][3]*100 for key in (first, second)]
            bottom.plot([0, 1], y, lw=2, color=c, label=label, marker="o")
            for i, v in enumerate(y):
                offset = (0.24 if first == "neither" else -0.24) if i == 0 else 0.
                bottom.text(i+(-.04 if i == 0 else .04), v+offset, f"{v:.2f}", color=c,
                            ha="right" if i == 0 else "left", va="center", fontsize=9)
        bottom.set_xticks([0, 1], ["Absent", "Present"])
        bottom.set_xlim(-.28, 1.28)
        bottom.set_xlabel("Attention input to MLP in all eight blocks")
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BFCAD4")
        ax.grid(axis="y", alpha=.24)
        ax.set_ylim(60, 76)
        ax.tick_params(axis="y", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Within-class win rate (%)")
    axes[0, 0].legend(ncol=4, bbox_to_anchor=(1.09, 1.4), loc="upper center", frameon=False)
    axes[1, 0].legend(ncol=2, bbox_to_anchor=(1.09, 1.24), loc="upper center", frameon=False)
    fig.subplots_adjust(top=.865, bottom=.09, hspace=.58, wspace=.15, left=.08, right=.97)
    fig.savefig(DIR.parent/"paths.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
