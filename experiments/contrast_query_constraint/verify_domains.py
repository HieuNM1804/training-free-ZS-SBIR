"""Paired domain differences and a replay against independently evaluated sketch logits."""

import numpy as np

from experiments.contrast_query_constraint.verify import ROOT, DIR, OLD, SPLITS, read, sha, effect
from experiments.sketch_contrast_transport.verify import DIR as CONTRAST

AXES = ("input", "permutation", "middle", "final")
COLS = ("logit_share", "operator_share", "squared_row_alignment", "spatial_cos2")


def check(s):
    p, original = DIR/f"domains-{s}.json", OLD/f"full-{s}.json"
    transfer = CONTRAST/f"transfer-full-{s}.json"
    m, ref = read(p), read(original)
    assert m["branch"] == "research/contrast-query-constraint" and m["commit"] == "b33f5f800518793c52ef908ed2766c69445a1db3"
    assert m["anchors"] == 0 and tuple(m["axes"]) == AXES and tuple(m["columns"]) == COLS
    for f in (p, original, transfer):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "coverage", "device", "seed"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(original.with_suffix(".npz")) as b, np.load(
            transfer.with_suffix(".npz")) as c:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], c[k])
        q, x, y = a["class_id"], a["sketch"].astype(float), a["photo"].astype(float)
        for role, z, n in (("sketch", x, len(q)), ("photo", y, m["photos"])):
            assert z.shape == (n, 4, 4) and np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1.00001
            np.testing.assert_allclose(z[:, -1, -2:], 1, atol=1e-6)
            np.testing.assert_allclose(z.mean(0), m["results"][role])
        err = np.abs(x[:, :2, 0]-c["ratio"].mean(1, dtype=float))
        print(s, "independent logit replay mean and max", err.mean(), err.max())
        assert err.mean() < 1e-5 and err.max() < .001
        src = y[a["source_id"]]
        for label, z in (("sketch", x), ("paired photo", src), ("gallery", y)):
            print(s, label, np.round(100*z.mean(0), 4))
        for i, k in enumerate(COLS):
            print(s, k, "paired change", effect(x[:, 0, i]-src[:, 0, i], q))
        for label, z in (("sketch", x), ("paired photo", src)):
            print(s, label, "observed minus trace ratio", effect(z[:, 0, 0]-z[:, 0, 1], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
