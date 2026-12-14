"""Reconcile each query-key interaction against the earlier contrast decomposition."""

from itertools import product

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR as CONTRAST, SPLITS, read, sha, effect, summary
from experiments.contrast_query_constraint.verify_factors import split_effect

DIR = ROOT/"docs/results/query-key-dependence/results"

BITS = ["".join(x) for x in product("01", repeat=4)]
MATCH = ("0000", "0011", "1100", "1111")


def check(s):
    p, previous = DIR/f"interactions-pilot-{s}.json", CONTRAST/f"factors-pilot-{s}.json"
    m, ref = read(p), read(previous)
    assert m["commit"] == "9606cba83260c6bf15b39f1f1a2ae1d6a4cefdf0" and m["branch"] == "research/query-key-dependence"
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
        q, z = a["class_id"], a["gram"]
        assert z.shape == (m["panel"], 4, 4) and np.isfinite(z).all()
        np.testing.assert_allclose(z.sum((1, 2)), 1, atol=1e-9)
        np.testing.assert_allclose(z, z.transpose(0, 2, 1), atol=1e-10)
        assert np.linalg.eigvalsh(z).min() > -1e-10
        np.testing.assert_allclose(z[:, :2, :2].sum((1, 2)), b["ratio"][:, :2].sum(1), atol=1e-8)
        np.testing.assert_allclose(z[:, 2:, 2:].sum((1, 2)), b["ratio"][:, 2:4].sum(1), atol=1e-8)
        print(s, "average Gram", np.round(z.mean(0), 6))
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
                    before = b[tag+"_"+kind]
                    err = abs(x[:, :2]-before[:, :2])
                    print(s, kind, tag, "replay", err.mean(0), err.max(0))
                    assert err.mean(0).max() < 5e-5 and err.max() < .010001
                    np.testing.assert_array_equal(x[:, -2]<11, before[:, -2]<11)
            terms = split_effect(v)
            common = (v["1100"]-v["0000"]+v["1111"]-v["0011"])/2
            own = (v["0011"]-v["0000"]+v["1111"]-v["1100"])/2
            np.testing.assert_allclose(common+own, v["1111"]-v["0000"], atol=1e-12)
            print(s, kind, "current, prior, keys, mean, residual, both", np.round(
                  [100*v[key][:, 0].mean() for key in ("0000", "1000", "0100", "1100", "0011", "1111")], 5))
            for label, value in zip(("prior", "keys", "query", "interaction",
                                     "keys_minus_prior", "grouped_mean", "grouped_remainder", "total"),
                                    (*terms, terms[1]-terms[0], common, own, common+own), strict=True):
                print(s, kind, label, "AP", effect(value[:, 0], q), "win", effect(value[:, 1], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
