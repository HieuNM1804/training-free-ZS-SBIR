"""Reconcile the four nested changes and test whether their energy predicts benefit."""

from itertools import permutations, product

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR, SPLITS, read, sha, effect, summary
from experiments.sketch_contrast_transport.verify import DIR as CONTRAST

BITS = ["".join(x) for x in product("01", repeat=4)]
MATCH = {"0000": "conditional", "1111": "static", "1010": "contrast", "0101": "residual"}


def split_effect(table):
    total = np.zeros((4, len(table["0000"]), 2))
    for order in permutations(range(4)):
        bits = list("0000")
        v = table["0000"]
        for j in order:
            bits[j] = "1"
            z = table["".join(bits)]
            total[j] += z-v
            v = z
    total /= 24
    np.testing.assert_allclose(total.sum(0), table["1111"]-table["0000"], atol=1e-12)
    return total


def check(s):
    p, previous = DIR/f"factors-pilot-{s}.json", CONTRAST/f"transfer-pilot-{s}.json"
    m, ref = read(p), read(previous)
    assert m["commit"] == "2d0e2af88161d367f8d31186f72b82f0a89ff8e8" and m["branch"] == "research/contrast-query-constraint"
    assert len(m["error"]) == 6 and max(m["error"]) < 1e-4 and len(m["results"]) == 32
    for f in (p, previous):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("phase", "split", "classes", "queries", "photos", "panel", "columns", "coverage",
              "bank", "anchors", "device", "seed"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        q, z = a["class_id"], a["ratio"]
        assert z.shape == (m["panel"], 6) and np.isfinite(z).all() and z[:, :4].min() >= 0
        np.testing.assert_allclose(z.sum(1), 1, atol=1e-9)
        print(s, "four power fractions and two cross terms", np.round(z.mean(0), 6))
        for kind in ("visual", "combined"):
            v = {}
            for tag in BITS:
                key = tag+"_"+kind
                x, r = a[key].astype(float), m["results"][key]
                summary(x, r)
                assert len(x) == len(q)
                np.testing.assert_allclose(x[:, 5].mean(), r["win"])
                v[tag] = x[:, [0, 5]]
                if tag in MATCH:
                    before = b[MATCH[tag]+"_"+kind]
                    err = abs(x[:, :2]-before[:, :2])
                    print(s, kind, tag, "replay", err.mean(0), err.max(0))
                    assert err.mean(0).max() < 5e-5 and err.max() < .010001
                    np.testing.assert_array_equal(x[:, -2]<11, before[:, -2]<11)
            terms = split_effect(v)
            common = (v["1100"]-v["0000"]+v["1111"]-v["0011"])/2
            own = (v["0011"]-v["0000"]+v["1111"]-v["1100"])/2
            np.testing.assert_allclose(common+own, v["1111"]-v["0000"], atol=1e-12)
            print(s, kind, "current, mean only, residual only, both", np.round(
                  [100*v[key][:, 0].mean() for key in ("0000", "1100", "0011", "1111")], 5))
            for label, value in zip(("mean_P", "mean_other", "remainder_P", "remainder_other",
                                     "mean_P_minus_remainder_P", "grouped_mean", "grouped_remainder", "total"),
                                    (*terms, terms[0]-terms[2], common, own, common+own), strict=True):
                print(s, kind, label, "AP", effect(value[:, 0], q), "win", effect(value[:, 1], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
