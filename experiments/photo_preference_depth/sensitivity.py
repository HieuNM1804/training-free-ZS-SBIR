"""Sensitivity to the definition of agreement. No table changes the retrieval score."""

import numpy as np

from experiments.photo_preference_depth.verify import ci, DIR, KEYS, SPLITS, STAGES


def sensitivity(split):
    with np.load(DIR/f"depth-{split}.npz") as d:
        f, h = d["fixed"], d["history"]
        shift, pairs = d["exposure"][:, 3, :, 0], d["pairs"]
        n = np.bincount(d["class_id"])
        query = lambda a: np.average(a, weights=n, axis=0)
        pair = lambda a: np.average(a, weights=pairs, axis=0)
        stats = pair(f[:, :, 1:5])
        scale = np.diag(stats)
        assert np.min(scale)>0
        relative = stats/np.sqrt(scale[:, None]*scale[None])
        print(split, "relative aggregate overlap", np.round(relative, 5))
        for j, name in enumerate(KEYS):
            # Match class mixture in this comparison with the cross-query statistic.
            same = f[:, j, -1]
            print(split, name, "same", round(pair(same), 5), "same minus cross", ci(same-f[:, j, 4], pairs))
        contrasts = {
            "H1 W over G": (f[:, 3, 2]-f[:, 3, 3], pairs),
            "H1 W over N": (f[:, 3, 2]-f[:, 3, 1], pairs),
            "H2 magnitude": (-shift[:, -1], n),
            "H2 late": (shift[:, 20]-.5*shift[:, -1], n),
            "H3 magnitude": (f[:, 0, 4], pairs),
            "H3 late": (.5*h[:, -1, 0, 4]-h[:, 20, 0, 4], pairs),
        }
        for label, (x, w) in contrasts.items():
            drop = (x@w-x*w)/(w.sum()-w)
            print(label, "positive classes", int((x>0).sum()), "equal class", round(x.mean(), 6),
                  "omit any one", np.round([drop.min(), drop.max()], 6))
        for i in range(19, 25):
            print(split, STAGES[i], "delta A", ci(shift[:, i]-shift[:, i-1], n),
                  "delta R", ci(h[:, i, 0, 4]-h[:, i-1, 0, 4], pairs),
                  "delta source", ci(h[:, i, 0, 5]-h[:, i-1, 0, 5], n))
        for label, seq in (("A", -query(shift)), ("R", pair(h[:, :, 0, 4]))):
            if seq[-1]>0:
                crossings = np.where(seq<seq[-1]/2)[0]
                earliest = crossings[-1]+1 if len(crossings) else 0
                print(split, label, "stable half", STAGES[earliest], "late/final", 1-seq[20]/seq[-1])


if __name__ == "__main__":
    for key in SPLITS[:2]:
        sensitivity(key)
