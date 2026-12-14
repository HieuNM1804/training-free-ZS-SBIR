"""Separate the expectation of an angular fraction from the ratio of traces."""

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR, SPLITS, read, sha, effect

COLS = ("patch", "key", "query", "affine", "actual", "patch_trace", "key_trace", "query_trace", "affine_trace")


def check(s):
    p, earlier = DIR/f"quadrature-{s}.json", DIR/f"domains-{s}.json"
    m, ref = read(p), read(earlier)
    assert m["commit"] == "bd2a57e5c81415d89eda8fea3ec4fc5e93e4abde" and tuple(m["columns"]) == COLS
    assert len(m["errors"]) == 5 and m["errors"][4] < 1e-8
    print(s, "quadrature check", m["errors"])
    assert max(m["errors"]) < 1e-5
    for f in (p, earlier):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "coverage", "device", "seed", "branch", "anchors"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(earlier.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, x, y = a["class_id"], a["sketch"].astype(float), a["photo"].astype(float)
        for role, z, n in (("sketch", x, len(q)), ("photo", y, m["photos"])):
            assert z.shape == (n, len(COLS)) and np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1.00001
            np.testing.assert_allclose(z.mean(0), m["results"][role])
            dif = abs(z[:, [4, 7]]-b[role][:, 0, :2])
            assert dif.mean(0).max() < 1e-6 and dif.max() < 1e-4
        src = y[a["source_id"]]
        for label, z in (("sketch", x), ("paired", src), ("full_photo", y), ("gap", x-src)):
            print(s, label, np.round(100*z.mean(0), 5))
            if label != "full_photo":
                contrasts = np.diff(z[:, :5], axis=1)
                np.testing.assert_allclose(contrasts.sum(1), z[:, 4]-z[:, 0], atol=1e-10)
                for i, key in enumerate(COLS[1:5]):
                    print(s, label, key, effect(contrasts[:, i], q))
                print(s, label, "actual minus query", effect(z[:, 4]-z[:, 2], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
