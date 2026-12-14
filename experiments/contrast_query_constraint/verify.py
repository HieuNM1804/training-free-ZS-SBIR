"""Check the projection, all pilot scores and the predeclared advancement rule."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/contrast-query-constraint/results"
KEYS = ("static", "conditional", "constrained", "remainder", "permuted", "same_length", "logits")


def check(split, phase="pilot"):
    p, reference = DIR/f"constraint-{phase}-{split}.json", OLD/f"full-{split}.json"
    m, baseline = read(p), read(reference)
    assert m["branch"] == "research/contrast-query-constraint" and m["commit"] == "0aabbfb928b1200d4121fdccad0ec522e33d15ac"
    assert max(m["error"]) < 1e-4 and len(m["results"]) == len(KEYS)*2
    for infile in (p, reference):
        assert sha(infile.with_suffix(".npz")) == read(infile)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == baseline[k]
    for k, h in m["sources"].items():
        assert h == (baseline["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as old:
        ids = np.flatnonzero(old["pilot"]) if phase == "pilot" else np.arange(m["queries"])
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], old[k][ids])
        assert len(ids) == m["panel"] and m["phase"] == phase
        q, z = a["class_id"], a["diagnostics"]
        assert z.shape == (len(q), 9) and np.isfinite(z).all() and z.min() >= 0
        assert (z[:, -1] <= 12).all()
        np.testing.assert_allclose(z[:, 0]**2+z[:, 1]**2, z[:, 2]**2)
        np.testing.assert_allclose(z[:, 0], z[:, 4])
        np.testing.assert_allclose(z[:, 5], z[:, 6]+z[:, 7], atol=1e-9)
        print(split, "ranks", z[:, -1].min(), z[:, -1].max(), "mean fraction of squared CLS shift",
              np.mean((z[:, 0]/z[:, 2])**2), "logit energy, residual, projected", z[:, 5:8].mean(0))
        results = {}
        for k in KEYS:
            row = []
            for kind in ("visual", "combined"):
                key = k+"_"+kind
                x, r = a[key].astype(float), m["results"][key]
                assert len(x) == len(ids)
                summary(x, r)
                np.testing.assert_allclose(x[:, 5].mean(), r["win"])
                row.append([r["ap_p"][0], 100*r["win"], r["source"], r["misses"]])
                if k == "static":
                    b = old[kind+"_static"][ids]
                    err = abs(x[:, :2]-b[:, :2])
                    assert err.mean(0).max() < 2e-5 and err.max() < .010001
                    np.testing.assert_array_equal(x[:, -2]<11, b[:, -2]<11)
            results[k] = np.array(row)
            print(split, k, "AP,win,top10,miss", np.round(row, 5).tolist())
        for kind in ("visual", "combined"):
            for k in KEYS:
                if k == "constrained":
                    continue
                delta = a["constrained_"+kind]-a[k+"_"+kind]
                print(split, kind, "minus", k, "AP", effect(delta[:, 0], q), "win", effect(delta[:, 5], q))
        return results


def advance(results):
    def avg(k):
        return np.mean([r[k] for r in results], axis=0)
    x = avg("constrained")
    return (all(r["constrained"][1, 0] >= 75 for r in results)
            and (x[1, :2]>avg("static")[1, :2]).all()
            and all(x[0, 0]>avg(k)[0, 0] for k in ("conditional", "permuted", "same_length")))


if __name__ == "__main__":
    reports = [check(s) for s in SPLITS[:2]]
    print("advance", advance(reports))
