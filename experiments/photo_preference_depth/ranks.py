"""Where do photo source ranks change? Integrate the within-class rank CDF exactly."""

import numpy as np

from experiments.photo_preference_depth.verify import DIR, SPLITS, ci
from experiments.photo_preference_depth.verify_paths import KEYS, decompose


def sections(percentile):
    # Integral from a to b of 1[u <= t], split at the first decile and median.
    boundaries = (0., .1, .5, 1.)
    out = np.stack([np.clip(b-percentile, 0., b-a)
                    for a, b in zip(boundaries, boundaries[1:])], -1)
    np.testing.assert_allclose(out.sum(-1), 1.-percentile, atol=1e-12)
    return out


def check(s):
    with np.load(DIR/f"paths-{s}.npz") as a, np.load(DIR/f"depth-{s}.npz") as b:
        labels = a["class_id"]
        n = np.bincount(labels)
        sizes = b["photos"][labels]
        u = np.stack([(a[k][:, 6].astype(float)-1)/(sizes-1) for k in KEYS], 1)
        assert (u>=0).all() and (u<=1).all()
        win = np.stack([a[k][:, 5] for k in KEYS], 1)
        np.testing.assert_allclose(1-u, win, atol=1e-7)
        z = sections(u)
        flat = np.stack([z[labels==c].mean(0) for c in range(len(n))])*100
        raw = flat[:, 3]-flat[:, 0]
        np.testing.assert_allclose(np.average(raw, weights=n, axis=0).sum(),
                                   100*(win[:, 3]-win[:, 0]).mean(dtype=float), atol=1e-5)
        print(s, "win points")
        for j, label in enumerate(("0-10", "10-50", "50-100")):
            parts = decompose(flat[:, :, j])
            order, mass = parts.sum(1).T
            print(label, "total", ci(raw[:, j], n), "order", ci(order, n), "mass", ci(mass, n))
        for k in (.01, .05, .10, .25, .5, .75, .90):
            d = (u<=k).astype(float)*100
            changes = np.bincount(labels, weights=d[:, 3]-d[:, 0])/n
            print(s, k, "CDF", np.round(d.mean(0)[[0, 3]], 4), "change", ci(changes, n))
        for field in (6, 7):
            old, new = [a[key][:, field]<11 for key in ("00", "11")]
            print(s, ("within", "all")[field-6], "old new gained lost",
                  old.sum(), new.sum(), (~old&new).sum(), (old&~new).sum())


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
