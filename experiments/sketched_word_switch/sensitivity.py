"""Check sensitivity to the sampling unit and to exact word-pair collisions."""

import numpy as np

from experiments.sketched_word_switch.verify import DIR, SPLITS, read, sha
from experiments.photo_preference_depth.verify import ci


def panels(labels, src):
    cls = np.bincount(labels)[labels]
    multiplicity = np.bincount(src)[src]
    count = cls-multiplicity
    assert (count>0).all()
    # Equal weights on source means, retaining original donor weights within each mean.
    return {"ordered": count.astype(float), "drawing": np.ones(len(count)),
            "source": 1./multiplicity, "class": 1./cls}


def estimate(x, labels, w):
    total = np.bincount(labels, weights=w)
    keep = total>0
    sums = np.bincount(labels, weights=x*w)
    return ci(sums[keep]/total[keep], total[keep])


def check(split):
    path = DIR/f"spatial-{split}.npz"
    assert read(path.with_suffix(".json"))["npz_sha256"]==sha(path)
    with np.load(path) as a:
        mask = a["levels"][a["source_id"], -1]==1
        sources, labels = a["source_id"][mask], a["class_id"][mask]
        counts = panels(labels, sources)
        d = a["comparisons"][mask, 0]-a["comparisons"][mask, 1]
        swap = a["swap"][mask]
        np.testing.assert_array_equal(counts["ordered"], swap[:, 0, -1])
        assert np.isclose(counts["source"].sum(), len(np.unique(sources)))
        assert np.isclose(counts["class"].sum(), len(np.unique(labels)))
        for name, w in counts.items():
            print(split, name, "profile over outside", np.average(d[:, 3], weights=w)/np.average(d[:, 2], weights=w),
                  "margin over half", estimate(d[:, 3]-.5*d[:, 2], labels, w))
            for i, k in enumerate(("outside", "spatial_rest", "free")):
                z = swap[:, i]
                # Contrast a target against its original mixture of donor sketches.
                print(name, k, "paired margin", estimate(z[:, 2], labels, w),
                      "paired win", estimate(100*z[:, 3], labels, w))
        # For duplicate ordered word pairs, both assignments have identical sums.
        # These contribute zero margin and half a win. No gallery row is changed.
        for i, name in enumerate(("outside", "spatial_rest", "free")):
            z = swap[:, i]
            diff = z[:, 4]
            ok = diff>0
            count = counts["ordered"]*diff
            v = (z[ok, 3]-.5*(1-diff[ok]))/diff[ok]
            assert v.min()>=-1e-9 and v.max()<=1+1e-9
            assert np.isclose((z[~ok, 3]-.5), 0.).all()
            print(split, "distinct", name, round(count.sum()),
                  "paired margin", estimate(z[ok, 2]/diff[ok], labels[ok], count[ok]),
                  "paired win", estimate(100*v, labels[ok], count[ok]))
        # Direct difference, same pairs and denominator in every contrast.
        for i in (1, 2):
            for j in (2, 3):
                print(split, "outside minus", i, j,
                      estimate(swap[:, 0, j]-swap[:, i, j], labels, counts["ordered"]))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
