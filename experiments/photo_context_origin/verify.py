"""Check each readout against its full-gallery ranks and the independent 0-to-8 endpoint."""

import numpy as np

from experiments.depth_asymmetry_controls.verify import DIR as OLD, ROOT, SPLITS, read, sha, effect
from experiments.last_query_specificity.verify import DIR as LABELS

DIR = ROOT/"docs/results/photo-context-origin/results"


def readout(a, key, n, record, photos):
    """Check a matched-photo diagnostic, without transferring ranks between gallery splits."""
    within, full = a[key+"_ranks"].T.astype(float)
    margin, win = (a[key+"_"+k].astype(float) for k in ("margin", "win"))
    assert np.isfinite(win).all() and np.isfinite(margin).all()
    assert (within >= 1).all() and (within <= full).all() and (full <= photos).all()
    np.testing.assert_allclose(win, 1-(within-1)/(n-1), atol=1e-7)
    np.testing.assert_allclose([win.mean(), within.mean(), full.mean()], record["means"][3:6])
    np.testing.assert_allclose(margin.mean(), record["means"][0]-record["means"][1], atol=1e-7)
    assert (full < 11).sum() == record["source"] and (within < 11).sum() == record["within"]
    assert (within <= n).all()
    return np.column_stack((win, full < 11, within < 11, margin))


def check(s):
    p, old, meta = (DIR/f"context-{s}.json", OLD/f"controls-{s}.json", LABELS/f"specificity-{s}.json")
    m, ref = read(p), read(old)
    assert m["branch"] == "research/photo-context-origin" and m["commit"] == "e2ddec3469440af0a1b4764e63512cad612e7585"
    assert m["seed"] == 42 and m["device"] == "Tesla T4" and m["anchors"] == 0 and max(m["errors"]) < 1e-4
    for f in (p, old, meta):
        r = read(f)
        assert r["npz_sha256"] == sha(f.with_suffix(".npz"))
        for key in ("classes", "split", "queries", "photos", "coverage"):
            assert m[key] == r[key]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b, np.load(
            meta.with_suffix(".npz")) as previous:
        for key in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        group, gallery = a["class_id"], previous["gallery_class"]
        np.testing.assert_array_equal(gallery[a["source_id"]], group)
        n = np.bincount(gallery)[group]
        change = np.abs(a["block8_ranks"]-b["forward_joint_ranks"])
        print(s, "replication changed ranks", np.count_nonzero(change, axis=0), "max", change.max(0))
        np.testing.assert_array_equal(a["block8_ranks"] < 11, b["forward_joint_ranks"] < 11)
        assert change.mean(0).max() < .02
        assert len(m["results"]) == 24
        vals = {}
        for key, result in m["results"].items():
            margin, win, ranks = (a[key+"_"+k].astype(float) for k in ("margin", "win", "ranks"))
            within, full = ranks.T
            assert np.isfinite(ranks).all() and (within >= 1).all() and (within <= full).all()
            assert (within <= n).all() and (full <= m["photos"]).all()
            np.testing.assert_allclose(win, 1-(within-1)/(n-1), atol=1e-7)
            means = result["means"]
            np.testing.assert_allclose([win.mean(), within.mean(), full.mean()], means[3:6], atol=1e-7)
            np.testing.assert_allclose(margin.mean(), means[0]-means[1], atol=1e-7)
            assert (full < 11).sum() == result["source"] and (within < 11).sum() == result["within"]
            vals[key] = np.column_stack([win, full < 11, within < 11, margin])
            print(s, key, "source", result["source"], "within", result["within"],
                  "win", round(win.mean()*100, 4), "margin", round(margin.mean(), 5))
        for first, second in [("block8", "one_token"), ("block8", "only_mlp"),
                              ("block8", "no_cls"), ("no_cls", "one_token"),
                              ("without_direct_attention", "only_mlp"), ("direct_attention", "direct_mlp")]:
            d = vals[first]-vals[second]
            print(s, first, "minus", second, "win", effect(d[:, 0], group), "source", effect(d[:, 1], group))
        baseline = vals["input"]
        attention = np.zeros_like(baseline)
        mlp = np.zeros_like(baseline)
        for j in range(1, 9):
            z, y = vals[f"attention{j}"], vals[f"block{j}"]
            attention += z-baseline
            mlp += y-z
            baseline = y
        np.testing.assert_allclose(attention+mlp, vals["block8"]-vals["input"], atol=1e-8)
        for name, delta in (("attention", attention), ("mlp", mlp)):
            print(s, "sequential", name, "win", effect(delta[:, 0], group), "source", effect(delta[:, 1], group))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
