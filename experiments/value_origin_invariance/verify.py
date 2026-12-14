"""Audit the physical invariance, numerical precision, and paired retrieval contrasts."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/value-origin-invariance/results"
KEYS = ("original", "folded", "mirror", "quotient", "quotient_folded", "quotient_mirror")


def check(split, phase="pilot"):
    p, reference = DIR/f"origins-{phase}-{split}.json", OLD/f"full-{split}.json"
    m, baseline = read(p), read(reference)
    assert m["branch"] == "research/value-origin-invariance" and m["commit"] == "c525fd1e6a82d9ad3c121ac96328b43dfad144cd"
    assert tuple(m["keys"]) == KEYS and len(m["error"]) == 7 and m["offset"] > 0
    assert max(m["error"][:3]) < 1e-9 and max(m["error"]) < 1e-4 and m["delta"] < 1e-4
    for infile in (p, reference):
        assert sha(infile.with_suffix(".npz")) == read(infile)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == baseline[k]
    for k, h in m["sources"].items():
        assert h == (baseline["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    print(split, "offset", m["offset"], "errors", m["error"], "scores", m["delta"])
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as old:
        ids = np.flatnonzero(old["pilot"]) if phase == "pilot" else np.arange(m["queries"])
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], old[k][ids])
        assert len(ids) == m["panel"] and m["phase"] == phase
        q = a["class_id"]
        for role, n in (("seen", 4096), ("sketch", len(ids)), ("photo", m["photos"])):
            z = a[role].astype(float)
            assert z.shape == (n, 9) and np.isfinite(z).all()
            assert np.abs(z[:, 1:5]).max() < 1.00001 and (z[:, [0, 5, 6, 7, 8]] > 0).all()
            print(split, role, "raw norm, axial cosine, three cosines, four distances", np.round(z.mean(0), 6))
        print(split, "source", np.round(a["photo"][a["source_id"]].mean(0, dtype=float), 6))
        results = {}
        for kind in ("visual", "combined"):
            orig = a["original_"+kind].astype(float)
            ref = old[kind+"_static"][ids]
            err = abs(orig[:, :2]-ref[:, :2])
            print(split, kind, "replay", err.mean(0), err.max(0))
            assert err.mean(0).max() < 2e-5 and err.max() < .010001
            np.testing.assert_array_equal(orig[:, -2]<11, ref[:, -2]<11)
            for tag in KEYS:
                key = tag+"_"+kind
                x, r = a[key].astype(float), m["results"][key]
                assert len(x) == len(ids)
                summary(x, r)
                np.testing.assert_allclose(x[:, 5].mean(), r["win"])
                results[key] = np.array([r["ap_p"][0], 100*r["win"], r["source"], r["misses"]])
                print(split, key, "AP,win,source,miss", np.round(results[key], 5))
                if tag.startswith("quotient_"):
                    delta = abs(x[:, :2]-a["quotient_"+kind][:, :2])
                    print(split, key, "rounding", delta.mean(0), delta.max(0))
                elif tag != "original":
                    d = x-orig
                    print(split, key, "change AP", effect(d[:, 0], q), "win", effect(d[:, 5], q))
        return results


def advance(results):
    def avg(tag):
        return np.mean([r[tag] for r in results], axis=0)
    x, y = avg("quotient_combined"), avg("original_combined")
    return (all(r["quotient_combined"][0]>75 for r in results) and x[3]<=y[3] and x[0]>y[0]
            and avg("quotient_visual")[0]>avg("original_visual")[0])


if __name__ == "__main__":
    reports = [check(s) for s in SPLITS[:2]]
    print("advance", advance(reports))
