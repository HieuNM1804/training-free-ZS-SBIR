"""Reconcile the three decision-preserving changes of coordinates against the original angles."""

import numpy as np

from experiments.paired_angle_factors.verify import ROOT, DIR as OLD, SPLITS, TAGS, read, sha, equal, comparison

DIR = ROOT/"docs/results/ordinal-pair-geometry/results"


def check(split):
    f = DIR/f"ordinal-{split}.json"
    old = OLD/f"angles-{split}.json"
    m, ref = read(f), read(old)
    assert m["branch"] == "research/ordinal-pair-geometry" and m["commit"] == "edfa55b370a02af6c81b13c714496c5ca2409253"
    for key in ("columns", "cross", "events", "split", "coverage", "queries", "photos",
                "device", "seed", "classes", "anchors"):
        assert m[key] == ref[key]
    assert m["replay"] < 1e-4 and m["error"] < 1e-5
    assert m["npz_sha256"] == sha(f.with_suffix(".npz"))
    assert ref["npz_sha256"] == sha(old.with_suffix(".npz"))
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k))
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        groups = b["class_id"]
        classes = np.arange(len(m["classes"]))
        counts = np.bincount(groups, weights=b["cls_original"][:, 0, 0])
        values = {k: a[k] for k in a.files}
        assert len(values) == 56 and values.keys() == m["means"].keys()
        for key, x in values.items():
            parts = key.split("__")
            n = x[:, 0]
            assert np.isfinite(x).all() and (n > 0).all() and len(n) == len(classes)
            equal(x[:, 1:].sum(0)/n.sum(), m["means"][key])
            if len(parts) == 2:
                equal(n, counts)
                equal(x[:, 1:4].sum(1), n)
                # All raw choices must be identical, including tied outcomes.
                equal(x[:, 1:5], values["scores__"+parts[1]][:, 1:5])
            else:
                base, target = [values[parts[0]+"__"+k] for k in parts[1:]]
                removed = counts-n
                assert (removed >= 0).all() and (removed <= base[:, -1]+target[:, -1]).all()
                z = x[:, 1:].reshape(len(n), 4, 3)
                equal(z.sum(-1), np.broadcast_to(n[:, None], z.shape[:2]))
                for col, original in ((0, base), (3, target)):
                    gap = original[:, 1:4]-z[:, col]
                    assert (gap >= 0).all() and (gap <= removed[:, None]).all()
                if removed.sum():
                    print(split, key, "undefined axes in exchange", removed.sum())
            if parts[0] == "embedding" and parts[1] in TAGS:
                prev = b["__".join(parts[1:])][:, 0]
                total = np.column_stack([np.bincount(groups, weights=prev[:, 0]*y)
                                         for y in prev[:, 1:].T])
                equal(n, np.bincount(groups, weights=prev[:, 0]))
                np.testing.assert_allclose(x[:, 1:], total, rtol=1e-8, atol=1e-5)
        for start, end in m["edges"]:
            for mode in m["modes"]:
                tag = mode+"__"+start+"__"+end
                if tag not in values:
                    continue
                x = values[tag]
                n = x[:, 0]
                old, h, o, new = (x[:, 1:]/n[:, None]).reshape(len(n), 4, 3).transpose(1, 0, 2)
                spread = (h-old+new-o)*.5
                rest = (o-old+new-h)*.5
                equal(spread+rest, new-old)
                def ci(change):
                    return comparison((change, np.ones(len(n))), n, classes)
                print(split, tag, "spread", ci(spread[:, 0]), "direction", ci(rest[:, 0]),
                      "total", ci((new-old)[:, 0]), "spread reverse", ci(spread[:, 1]))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
