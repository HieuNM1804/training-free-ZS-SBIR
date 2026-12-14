"""Verify the paired channel intervention at fixed geometry and displacement."""

import numpy as np

from experiments.sketch_contrast_transport.verify import ROOT, DIR, SPLITS, read, sha, effect, summary

KEYS = ("native", "flip", "free", "target_plus", "control_plus", "target_minus", "control_minus")


def check(split):
    file, earlier = DIR/f"gram-pilot-{split}.json", DIR/f"contrast-pilot-{split}.json"
    m, ref = read(file), read(earlier)
    assert m["commit"] == "a4bf4f18b149bdde9955d9a3c344ac13b44b5c77" and len(m["results"]) == 14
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
        q, r = a["class_id"], a["perturbation"]
        assert r.shape == (len(q), 7, 2) and np.isfinite(r).all()
        assert r.min() >= 0 and r.max() <= 2.000001
        assert len(m["error"]) == 8 and max(m["error"][:6]) < 1e-8
        assert m["error"][6] < 1e-5
        assert r[:, [0, 2, 4, 6], 1].max() < 1e-8 and (r[:, [1, 3, 5], 1] > 0).all()
        np.testing.assert_allclose(r[:, 3:, 0], np.minimum(r[:, 1:2, 0], r[:, 2:3, 0]).repeat(4, axis=1))
        print(split, "relative displacements and contrast response", np.round(r.mean(0), 6))
        print(split, "numerical errors", m["error"])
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
            for left, right in (("flip", "native"), ("free", "native"), ("flip", "free"),
                                ("target_plus", "control_plus"), ("target_minus", "control_minus")):
                delta = vals[left]-vals[right]
                print(split, kind, left, "minus", right, "AP", effect(delta[:, 0], q),
                      "wins", effect(delta[:, 5], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
