"""Do frozen seen photo movements reproduce the observed directional advantage?"""

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR, OLD, SPLITS, read, sha, effect

COLS = ("actual", "reference", "mean", "remainder", "initial", "current", "centered_reference",
        "percentile", "cosine", "relative_norm")


def check(s):
    p, previous = DIR/f"reference-{s}.json", DIR/f"quadrature-{s}.json"
    m, ref, locked = read(p), read(previous), read(OLD/f"full-{s}.json")
    assert m["commit"] == "b78d9cf5e24524117b975d5f8fabe013cd53d7b9" and tuple(m["columns"]) == COLS
    assert m["bank"] == locked["bank"] and m["anchors"] == locked["anchors"] == 4096
    assert len(m["errors"]) == 10
    print(s, "errors", m["errors"])
    assert max(m["errors"][:7]+m["errors"][8:]) < 1e-4
    for f in (p, previous):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "coverage", "device", "seed", "branch"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        q = a["class_id"]
        for role, n in (("sketch", len(q)), ("photo", m["photos"])):
            z = a[role]
            assert z.shape == (n, 10) and np.isfinite(z).all()
            assert z[:, :8].min() >= 0 and z[:, :8].max() < 1.00001
            assert abs(z[:, 8]).max() < 1.00001 and z[:, 9].min() >= 0
            np.testing.assert_allclose(z.mean(0), m["results"][role])
            err = abs(z[:, 0]-b[role][:, 4])
            assert err.mean() < 1e-5 and err.max() < 1e-4
            print(s, role, "replay", err.mean(), err.max())
        x, y = a["sketch"], a["photo"][a["source_id"]]
        for label, z in (("sketch", x), ("source", y), ("gap", x-y)):
            print(s, label, np.round(100*z.mean(0), 6))
            for k, i, j in (("minus_reference", 0, 1), ("minus_mean", 0, 2), ("centered", 3, 6)):
                print(s, label, k, effect(z[:, i]-z[:, j], q))
        diff = b["sketch"][:, 3]-b["photo"][b["source_id"], 3]
        print(s, "reference minus spherical", effect(x[:, 1]-y[:, 1]-diff, q))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
