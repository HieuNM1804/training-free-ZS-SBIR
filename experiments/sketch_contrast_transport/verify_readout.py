"""Check whether causal reliance persists as an explicit component of the final read."""

import numpy as np

from experiments.sketch_contrast_transport.verify import ROOT, DIR, SPLITS, read, sha, effect, summary

KEYS = ("native", "mean", "only", "remove", "reflect", "permuted", "wrong_only")


def check(split):
    file, earlier = DIR/f"readout-pilot-{split}.json", DIR/f"contrast-pilot-{split}.json"
    m, ref = read(file), read(earlier)
    assert m["commit"] == "77282d9144f43a6575f215d76ec3878c81f21460" and len(m["results"]) == 14
    assert m["npz_sha256"] == sha(file.with_suffix(".npz")) and max(m["error"]) < 1e-4
    assert ref["npz_sha256"] == sha(earlier.with_suffix(".npz"))
    for k in ("split", "classes", "queries", "photos", "coverage", "bank", "branch",
              "anchors", "device", "seed", "phase", "panel", "columns"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(file.with_suffix(".npz")) as a, np.load(earlier.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, ratios = a["class_id"], a["ratio"].astype(float)
        assert ratios.shape == (len(q), 12, 2) and np.isfinite(ratios).all()
        assert ratios.min() >= 0 and ratios.max() <= 1.00001
        print(split, "readout spatial energy", np.round(100*ratios.mean((0, 1)), 5))
        for kind in ("visual", "combined"):
            vals = {}
            for k in KEYS:
                key = k+"_"+kind
                v = vals[k] = a[key].astype(float)
                meta = m["results"][key]
                summary(v, meta)
                np.testing.assert_allclose(meta["win"], v[:, 5].mean())
                print(split, kind, k, np.round(meta["ap_p"], 5), meta["source"], round(100*meta["win"], 3))
            err = abs(vals["native"][:, :2]-b["native_"+kind][:, :2])
            assert err.mean(0).max() < 2e-5 and err.max() < .010001
            np.testing.assert_array_equal(vals["native"][:, -2]<11, b["native_"+kind][:, -2]<11)
            y, avg, only, other, flip, permuted, wrong = [vals[k] for k in KEYS]
            early = b["protect_"+kind].astype(float)
            contrast = ((only-avg)+(y-other))/2
            rest = ((other-avg)+(y-only))/2
            np.testing.assert_allclose(contrast+rest, y-avg, atol=1e-12)
            for key, d in (("remove-original", other-y), ("remove-internal", other-early),
                           ("remove-permuted", other-permuted), ("only-wrong", only-wrong),
                           ("reflect", flip-y), ("contrast", contrast), ("rest", rest)):
                print(split, kind, key, "AP", effect(d[:, 0], q), "wins", effect(d[:, 5], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
