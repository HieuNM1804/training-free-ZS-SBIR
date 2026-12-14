"""Compare eight single-block interventions with full-image pilots and paired class effects."""

import numpy as np

from experiments.sketch_contrast_transport.verify import ROOT, DIR, SPLITS, read, sha, effect, summary

CONDITIONS = ("drop", "reflect", "shrink", "permuted")


def check(split):
    f, old = DIR/f"single-pilot-{split}.json", DIR/f"contrast-pilot-{split}.json"
    m, ref = read(f), read(old)
    assert m["commit"] == "6cc91755198f8bf5c92c755cdeaf2afa8d2798a8" and len(m["results"]) == 66
    assert m["npz_sha256"] == sha(f.with_suffix(".npz")) and max(m["error"]) < 1e-4
    assert ref["npz_sha256"] == sha(old.with_suffix(".npz"))
    for k in ("split", "classes", "queries", "photos", "coverage", "bank", "branch",
              "anchors", "device", "seed", "phase", "panel"):
        assert m[k] == ref[k]
    assert m["columns"]["visual"] == ref["columns"] and m["columns"]["layout"] == ref["columns"][2:]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, ratios = a["class_id"], a["ratio"]
        assert ratios.shape == (len(q), 8, 2) and np.isfinite(ratios).all()
        assert ratios.min() >= 0 and ratios.max() <= 1.000001
        assert (np.bincount(q) == 32).all()
        for col, name in ((0, "contrast"), (1, "permutation")):
            print(split, name, "mean energy percent", np.round(ratios[:, :, col].mean(0)*100, 3))
        for kind in ("visual", "layout"):
            k = "native_"+kind
            offset = 0 if kind == "visual" else 2
            x, y = a[k], b[k][:, offset:]
            np.testing.assert_array_equal(x[:, -2]<11, y[:, -2]<11)
            dif = abs(x-y)
            assert dif[:, -2].mean() < .1 and dif[:, 5-offset].mean() < .0001
            if not offset:
                assert dif[:, :2].mean(0).max() < 2e-5 and dif[:, :2].max() < .010001
        vals = {}
        for tag in ("native", *(f"{k}{i}" for k in CONDITIONS for i in range(1, 9))):
            v, r = a[tag+"_visual"].astype(float), a[tag+"_layout"].astype(float)
            vm, rm = (m["results"][tag+"_"+kind] for kind in ("visual", "layout"))
            summary(v, vm)
            assert r.shape == (len(q), 7) and np.isfinite(r).all()
            assert (r[:, 4] >= 1).all() and (r[:, 4] <= r[:, 5]).all() and (r[:, 5] <= m["photos"]).all()
            assert rm["source"] == (r[:, 5]<11).sum()
            np.testing.assert_allclose([v[:, 5].mean(), r[:, 3].mean()], [vm["win"], rm["win"]])
            vals[tag] = np.column_stack((v[:, 0], r[:, 3], v[:, 5], r[:, 5]<11))
        print(split, "unaltered", 100*vals["native"].mean(0))
        changes = {}
        for k in CONDITIONS:
            d = np.stack([vals[k+str(i)]-vals["native"] for i in range(1, 9)])
            changes[k] = d.mean(0)
            print(split, k, "AP delta", np.round(100*d[:, :, 0].mean(1), 4),
                  "layout win delta", np.round(100*d[:, :, 1].mean(1), 4))
        for null in ("permuted", "shrink"):
            changes["drop minus "+null] = changes["drop"]-changes[null]
        for k, z in changes.items():
            print(split, k, "average AP", effect(z[:, 0], q), "layout wins", effect(z[:, 1], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
