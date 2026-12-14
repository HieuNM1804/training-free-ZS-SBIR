"""Compare equal-rank intervention types including direct centered-logit reconstruction error."""

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR, SPLITS, read, sha, effect, summary

KEYS = ("static", "conditional", "constrained", "permuted", "random", "patch_pc", "head_pc", "head_orthogonal")


def check(split):
    p, old = DIR/f"spectrum-pilot-{split}.json", DIR/f"constraint-pilot-{split}.json"
    m, ref = read(p), read(old)
    assert m["commit"] == "01c5a8e7892c9d6b9e13710cdf1778abcd29ecff" and m["branch"] == "research/contrast-query-constraint"
    assert max(m["error"]) < 1e-4 and len(m["results"]) == len(KEYS)*2
    for path in (p, old):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors",
              "device", "seed", "phase", "panel"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, z = a["class_id"], a["diagnostics"]
        assert z.shape == (len(q), 6, 5) and np.isfinite(z).all()
        assert (z[:, :, 4] == 12).all() and (z[:, :, 1] <= 1.000001).all()
        assert abs(z[:, :, [0, 2, 3]]).max() < 1.000001 and z[:, :, 0].min() >= 0
        np.testing.assert_allclose(z[:, 0, 2:4], 1, atol=1e-7)
        for j, idx in enumerate((0, 3)):
            np.testing.assert_allclose(z[:, j, 0], (b["diagnostics"][:, idx]/b["diagnostics"][:, 2])**2,
                                       atol=1e-8)
        for i, tag in enumerate(KEYS[2:]):
            print(split, tag, "shift2, explained, row cos2, movement cos", np.round(z[:, i, :4].mean(0), 6))
        for kind in ("visual", "combined"):
            values = {}
            for tag in KEYS:
                key = tag+"_"+kind
                v = values[tag] = a[key].astype(float)
                r = m["results"][key]
                summary(v, r)
                np.testing.assert_allclose(v[:, 5].mean(), r["win"])
                if tag in KEYS[:4]:
                    err = abs(v[:, :2]-b[key][:, :2])
                    assert err.mean(0).max() < 2e-5 and err.max() < .010001
                    np.testing.assert_array_equal(v[:, -2]<11, b[key][:, -2]<11)
                print(split, kind, tag, "AP", round(r["ap_p"][0], 5), "source", r["source"])
            for tag in KEYS[3:]:
                delta = values["constrained"]-values[tag]
                print(split, kind, "minus", tag, "AP", effect(delta[:, 0], q), "win", effect(delta[:, 5], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
