"""Measure attribution to sketch input contrast when changing just the final query."""

import numpy as np

from experiments.sketch_contrast_transport.verify import ROOT, DIR, OLD, SPLITS, read, sha, effect, summary

KEYS = ("static", "conditional", "contrast", "residual", "permuted", "other")


def check(split, phase="pilot"):
    file = DIR/f"transfer-{phase}-{split}.json"
    earlier = DIR/f"contrast-pilot-{split}.json" if phase == "pilot" else OLD/f"full-{split}.json"
    m, ref = read(file), read(earlier)
    assert m["commit"] == "d6fb8a65b21bc3f9f652cbf02a5a4cc2a37b0874" and len(m["results"]) == 12
    assert m["npz_sha256"] == sha(file.with_suffix(".npz")) and max(m["error"]) < 1e-4
    assert ref["npz_sha256"] == sha(earlier.with_suffix(".npz"))
    for k in ("split", "classes", "queries", "photos", "coverage", "bank",
              "anchors", "device", "seed", "columns"):
        assert m[k] == ref[k]
    assert m["branch"] == "research/sketch-contrast-transport" and m["phase"] == phase
    assert m["panel"] == (ref["panel"] if phase == "pilot" else ref["queries"])
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(file.with_suffix(".npz")) as a, np.load(earlier.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, ratios = a["class_id"], a["ratio"].astype(float)
        assert ratios.shape == (len(q), 12, 2) and np.isfinite(ratios).all()
        assert ratios.min() >= 0 and ratios.max() <= 1.00001
        print(split, phase, "query change spatial energy", np.round(100*ratios.mean((0, 1)), 5))
        if phase == "full":
            with np.load(DIR/f"transfer-pilot-{split}.npz") as pilot:
                ids = pilot["query_index"]
                np.testing.assert_array_equal(ids, np.flatnonzero(b["pilot"]))
                np.testing.assert_allclose(ratios[ids], pilot["ratio"], atol=2e-4)
                for k in m["results"]:
                    err = abs(a[k][ids, :2]-pilot[k][:, :2])
                    assert err.mean(0).max() < 2e-5 and err.max() < .010001
                    np.testing.assert_array_equal(a[k][ids, -2] < 11, pilot[k][:, -2] < 11)
        for kind in ("visual", "combined"):
            original = "native_"+kind if phase == "pilot" else kind+"_static"
            vals = {}
            for k in KEYS:
                key = k+"_"+kind
                v = vals[k] = a[key].astype(float)
                meta = m["results"][key]
                summary(v, meta)
                np.testing.assert_allclose(meta["win"], v[:, 5].mean())
                print(split, phase, kind, k, np.round(meta["ap_p"], 5), meta["source"], round(100*meta["win"], 3))
            err = abs(vals["static"][:, :2]-b[original][:, :2])
            assert err.mean(0).max() < 2e-5 and err.max() < .010001
            np.testing.assert_array_equal(vals["static"][:, -2]<11, b[original][:, -2]<11)
            fixed, base, part, other, wrong, rest = [vals[k] for k in KEYS]
            gain = ((part-base)+(fixed-other))/2
            second = ((other-base)+(fixed-part))/2
            null = ((wrong-base)+(fixed-rest))/2
            np.testing.assert_allclose(gain+second, fixed-base, atol=1e-10)
            for key, value in (("total", fixed-base), ("contrast", gain), ("residual", second),
                               ("null", null), ("minus_null", gain-null), ("minus_residual", gain-second)):
                print(split, phase, kind, key, "AP", effect(value[:, 0], q), "win", effect(value[:, 5], q))
                if phase == "full":
                    outside = ~b["pilot"]
                    print(split, "complement", kind, key, "AP", effect(value[outside, 0], q[outside]))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
        check(s, "full")
