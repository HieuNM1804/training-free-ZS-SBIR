"""Verify the per-head mass and logit mean, then evaluate the fixed lexical intervention."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/lexical-key-response/results"
KEYS = ("native", "response", "prior", "mean", "full", "permuted", "inverse", "mass_only", "mean_only", "joint")


def check(split, phase="pilot"):
    p, reference = DIR/f"support-{phase}-{split}.json", OLD/f"full-{split}.json"
    m, baseline = read(p), read(reference)
    assert m["branch"] == "research/lexical-key-response" and m["commit"] == "c64da35dc48ebecb21d5eea39363ee0d653975f3"
    assert max(m["error"]) < 1e-5 and tuple(m["keys"]) == KEYS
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
        q, z = a["class_id"], a["energy"]
        assert z.shape == (len(q), len(KEYS), 5) and np.isfinite(z).all()
        assert z.min() >= 0 and z[:, :, [0, 1, 3, 4]].max() <= 1.00001
        assert z[:, :7, 2].max() < 1e-5 and z[:, -1, 2].max() < 1e-5
        assert z[:, :-1, 4].max() < 1e-5 and z[:, -1, 4].mean() > 0
        assert z[:, 0].max() < 1e-5
        np.testing.assert_allclose(z[:, 1, 0], z[:, 7, 0])
        np.testing.assert_allclose(z[:, 8, 0], 0.)
        for k, row in zip(KEYS, z.mean(0, dtype=float), strict=True):
            print(split, k, "site TV, word TV, shift, flip, head TV", np.round(row, 7))
        orig = a["native"]
        b = old["combined_static"][ids]
        err = abs(orig[:, :2]-b[:, :2])
        print(split, "replay", err.mean(0), err.max(0))
        assert err.mean(0).max() < 2e-5 and err.max() < .010001
        np.testing.assert_array_equal(orig[:, -2]<11, b[:, -2]<11)
        results = {}
        for k in KEYS:
            x, r = a[k].astype(float), m["results"][k]
            assert len(x) == len(ids)
            summary(x, r)
            np.testing.assert_allclose(x[:, 5].mean(), r["win"])
            results[k] = np.array([r["ap_p"][0], 100*r["win"], r["source"], r["misses"]])
            corrected = np.sum((orig[:, 1] == 0) & (x[:, 1]>0))
            broken = np.sum((orig[:, 1] > 0) & (x[:, 1]==0))
            assert corrected-broken == (orig[:, 1]==0).sum()-r["misses"]
            print(split, k, "AP,win,source,miss", np.round(results[k], 5), "corrected/broken", corrected, broken)
            if k != "response":
                d = a["response"]-x
                print(split, "response minus", k, "AP", effect(d[:, 0], q), "win", effect(d[:, 5], q))
        return results


def advance(results):
    def avg(k):
        return np.mean([r[k] for r in results], axis=0)
    x = avg("response")
    return (all(r["response"][0]>75 for r in results) and x[3]<=avg("native")[3]
            and all(x[0]>avg(k)[0] for k in ("native", "permuted", "prior")))


if __name__ == "__main__":
    reports = [check(s) for s in SPLITS[:2]]
    print("advance", advance(reports))
