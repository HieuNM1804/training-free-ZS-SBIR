"""Audit bank concentration, held-out moments and both prespecified pilot gates."""

import numpy as np

from experiments.static_patch_read.verify import DIR as OLD, ROOT, SPLITS, read, sha, summary, effect

DIR = ROOT/"docs/results/conditional-photo-offset/results"
CS = {"pilot": "aac7e6ba3491927e9f161f3bbe23e9d2c05e4a61", "paired-pilot": "fddfca33a7f2c86500f1964da033ec9e13de64e5",
      "replay-pilot": "2139798b224af86cbcd4a30599b10758c1f64e53"}


def validate(split, phase):
    path = DIR/f"{phase}-{split}.json"
    old = OLD/f"full-{split}.json"
    m, refr = read(path), read(old)
    assert m["device"] == "Tesla T4" and m["phase"] == "pilot"
    assert m["branch"] == "research/conditional-photo-offset" and m["commit"] == CS[phase]
    assert m["error"] < 1e-5 and m["npz_sha256"] == sha(path.with_suffix(".npz"))
    assert refr["npz_sha256"] == sha(old.with_suffix(".npz"))
    for k in ("seed", "anchors", "bank", "queries", "photos", "coverage", "columns", "classes", "split"):
        assert m[k] == refr[k]
    for k, h in m["sources"].items():
        if phase == "paired-pilot" and k == "experiments/conditional_photo_offset/paired.py":
            k = "experiments/conditional_photo_offset/paired_v1.py"
        assert h == (refr["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(path.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        ids = np.flatnonzero(b["pilot"])
        assert m["panel"] == len(ids) and len(ids) == 32*len(m["classes"])
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k][ids])
        diff = abs(a["original"][:, :2]-b["combined_static"][ids, :2])
        assert diff.mean(0).max() < 1e-5 and diff.max() < .010001
        n, energy = a["support"], a["norms"].astype(float)**2
        assert n.shape == energy.shape == (601,)
        assert ((n > 1) & (n <= 4096)).all()
        assert ((energy >= 0) & (energy <= 1)).all()
        if phase == "replay-pilot":
            held = a["holdout"]
            assert held.shape == (2, 2, 601) and np.isfinite(held).all()
            np.testing.assert_allclose(a["reference_intercept"], (energy-1/n)/(1-1/n), atol=1e-6, rtol=1e-5)
            print(split, "effective", np.quantile(n, [0, .5, 1]), "corr", np.corrcoef(energy, 1/n)[0, 1])
            print("average", held.mean((0, 2)), "absolute", abs(held).mean((0, 2)),
                  "mse", (held**2).mean((0, 2)), "improved", (abs(held[:, 1]) < abs(held[:, 0])).mean())
        for name, meta in m["results"].items():
            x = a[name]
            assert len(x) == m["panel"]
            summary(x, meta)
            np.testing.assert_allclose(x[:, 5].mean(dtype=float), meta["win"])
            print(split, phase, name, np.round(meta["ap_p"], 4), meta["source"], meta["misses"],
                  "AP", effect(x[:, 0]-a["original"][:, 0], a["class_id"]),
                  "win", effect(x[:, 5]-a["original"][:, 5], a["class_id"]))
        return {k: a[k] for k in a.files}


def verify():
    collected = {}
    for phase, candidate in (("pilot", "conditional"), ("replay-pilot", "paired")):
        status = []
        for s in SPLITS[:2]:
            z = collected[phase, s] = validate(s, phase)
            if phase == "replay-pilot":
                initial = validate(s, "paired-pilot")
                assert z.keys()-initial.keys() == {"reference_intercept"}
                for key, x in initial.items():
                    np.testing.assert_array_equal(z[key], x)
                other = collected["pilot", s]
                for key in ("original", "conditional", "norms", "support"):
                    np.testing.assert_allclose(other[key], z[key], atol=1e-5)
            status.append([(z[candidate][:, [0, 5]]-z[k][:, [0, 5]]).mean(0, dtype=float)
                           for k in ("original", "permuted")])
        for k in ("support", "norms"):
            np.testing.assert_array_equal(collected[phase, SPLITS[0]][k], collected[phase, SPLITS[1]][k])
        ok = (np.mean(status, axis=0) > 0).all()
        if phase == "replay-pilot":
            a, b = [collected[phase, s]["holdout"] for s in SPLITS[:2]]
            np.testing.assert_array_equal(a, b)
            ok &= abs(a[:, 1]).mean() < abs(a[:, 0]).mean()
        print(phase, "differences from locked and shuffled", np.round(100*np.mean(status, axis=0), 5))
        print(phase, "eligible", ok)
        assert not ok


if __name__ == "__main__":
    verify()
