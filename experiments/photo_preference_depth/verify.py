"""Verify the locked read, different-source overlap and the three directional predictions."""

import ast

import numpy as np

from experiments.cls_ranking_mechanism.verify import COUNTS
from experiments.conditional_name_residual.verify import DIR as WG
from experiments.name_concentration_origin.verify import DIR as FACTORS
from experiments.static_patch_read.verify import ROOT, SPLITS, read, sha, summary

DIR = ROOT/"docs/results/photo-preference-depth/results"
KEYS = ("native", "word", "geometry", "locked")
STAGES = ("input",)+tuple(f"{tag}{i}" for i in range(1, 13) for tag in ("attn", "mlp"))
PATHS = ("together", "photo", "sketch")
COLS = ("repeat", *KEYS, "source_top", "win", "chosen_A", "donor_source", "same_locked")


def ci(delta, weights):
    """Resample whole classes and recompute the weighted ratio for each sample."""
    rng = np.random.default_rng(42)
    ids = rng.integers(len(weights), size=(5000, len(weights)))
    point = np.average(delta, weights=weights)
    z = np.average(delta[ids], weights=weights[ids], axis=1)
    return np.round([point, *np.quantile(z, [.025, .975])], 6)


def report(data):
    fixed, history, exposure = data["fixed"], data["history"], data["exposure"]
    pairs, queries = data["pairs"], np.bincount(data["class_id"])
    avg = lambda x: np.average(x, weights=queries, axis=0)
    avg_pair = lambda x: np.average(x, weights=pairs, axis=0)
    for j, name in enumerate(KEYS):
        print(name, "repeat and agreement", np.round(avg_pair(fixed[:, j, :5]), 6),
              "source, win, A, donor, same", np.round(avg(fixed[:, j, 5:]), 6),
              "reflected", round(avg(data["reflected"][:, j]), 6))
        print(name, "source minus other", ci(fixed[:, j, 5]-fixed[:, j, 8], queries))
    for i in (0, 2):
        print("H1 word minus", KEYS[i], ci(fixed[:, 3, 2]-fixed[:, 3, i+1], pairs))
    shift = exposure[:, -1, :, 0]
    print("H2 locked A shift", ci(shift[:, -1], queries),
          "early - half final", ci(shift[:, 20]-.5*shift[:, -1], queries))
    print("H3 native to locked", ci(fixed[:, 0, 4], pairs))
    for i, name in enumerate(PATHS):
        z = history[:, :, i, 4]
        print("H3", name, "half final - early", ci(.5*z[:, -1]-z[:, 20], pairs))
    for i, label in enumerate(STAGES):
        print(label, "R(locked)", np.round(avg_pair(history[:, i, :, 4]), 5),
              "repeat", np.round(avg_pair(history[:, i, :, 0]), 5),
              "win", np.round(avg(history[:, i, :, 6]), 5),
              "A, sd, gap selected", np.round(avg(exposure[:, -1, i]), 5),
              "A diff", np.round([avg(data[key][:, i, 0]-data["paired"][:, i, 0])
                                  for key in ("drawing", "same")], 5))
    for i in (20, 21, 22, 23, 24):
        print(STAGES[i], "same query", np.round(avg(history[:, i, :, -1]), 6),
              "source lift", np.round(avg(history[:, i, :, 5]-history[:, i, :, 8]), 6),
              "R(native)", np.round(avg_pair(history[:, i, :, 1]), 6))


def check(split):
    path = DIR/f"depth-{split}.json"
    old = WG/f"conditional-full-{split}.json"
    peer = FACTORS/f"factors-full-{split}.json"
    meta, ref = read(path), read(old)
    assert meta["branch"]=="research/photo-preference-depth"
    assert meta["commit"]=="5180967426906569d10791505e8edb6f87b11b64"
    assert meta["replay"]<1e-4 and meta["k"]==10
    assert (tuple(meta["selectors"]), tuple(meta["paths"]), tuple(meta["stages"]))==(KEYS, PATHS, STAGES)
    assert tuple(meta["metrics"])==COLS and meta["profiles"]==["A", "sd", "top_gap"]
    for file in (path, old, peer):
        info = read(file)
        assert sha(file.with_suffix(".npz"))==info["npz_sha256"]
        for key in ("seed", "anchors", "bank", "device", "split", "queries", "photos", "classes", "coverage"):
            assert info[key]==ref[key]
    script = "experiments/photo_preference_depth/study.py"
    assert {script, "tf_sbir/photo_preference_depth.py"}.issubset(meta["sources"])
    for key, value in meta["sources"].items():
        assert value==(ref["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert meta["plan"]==plan
    with np.load(path.with_suffix(".npz")) as d, np.load(old.with_suffix(".npz")) as b, \
            np.load(peer.with_suffix(".npz")) as a:
        for name in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(d[name], b[name])
            np.testing.assert_array_equal(d[name], a[name])
        assert all(np.isfinite(d[k]).all() for k in d.files)
        labels, src = d["class_id"], d["source_id"]
        n, c = np.bincount(labels), len(meta["classes"])
        pairs = np.bincount(labels, weights=n[labels]-np.bincount(src)[src])
        np.testing.assert_array_equal(d["pairs"], pairs)
        assert pairs.sum()==COUNTS[split][0] and d["photos"].sum()==meta["photos"]
        assert (d["photos"]>meta["k"]).all() and len(n)==c
        x = d["original"]
        summary(x, meta["original"])
        print(split, meta["original"], "redraw-excluded pairs", pairs.sum())
        error = abs(x[:, :2]-b["original"][:, :2])
        assert error.mean(0).max()<2e-5 and error.max()<.010001
        for field, j, t in (("same", 2, 0), ("drawing", 0, 0), ("paired", 0, 1)):
            values = a["levels"][:, j, t, :2]
            means = np.stack([values[labels==l].mean(0) for l in range(c)])
            np.testing.assert_allclose(d[field][:, -1, :2], means, atol=2e-5)
            assert d[field].shape==(c, 25, 3)
        h, f, e = d["history"], d["fixed"], d["exposure"]
        assert h.shape==(c, 25, 3, len(COLS)) and f.shape==(c, len(KEYS), len(COLS))
        assert e.shape==(c, 4, 25, 3) and d["reflected"].shape==(c, 4)
        np.testing.assert_allclose(e[:, :, -1, 0], f[:, :, 7], atol=1e-10)
        np.testing.assert_allclose(f[:, :, 1:5], f[:, :, 1:5].transpose(0, 2, 1), atol=1e-10)
        np.testing.assert_allclose(np.diagonal(f[:, :, 1:5], axis1=1, axis2=2), f[:, :, 0], atol=1e-10)
        np.testing.assert_allclose(h[:, 0, :2, :5], 0., atol=1e-10)
        np.testing.assert_allclose(h[:, 0, :2, 6], .5, atol=1e-10)
        np.testing.assert_allclose(h[:, 0, 0, 5], 10/d["photos"], atol=1e-10)
        np.testing.assert_allclose(h[:, 0, 0, 8], 10/d["photos"], atol=1e-10)
        assert abs(e[:, :, 0, :]).max()<1e-5
        for y in (h, f):
            assert abs(y[..., :5]).max()<=1+1e-9
            assert y[..., [5, 6, 8]].min()>=0 and y[..., [5, 6, 8]].max()<=1+1e-9
        error = abs(h[:, -1]-f[:, 0, None, :])
        print("fixed versus local lens", error.max(), error.mean())
        assert error.max()<.001 and error.mean()<1e-5
        np.testing.assert_allclose(h[:, -1], np.repeat(h[:, -1, :1], 3, axis=1), atol=1e-10)
        report(d)


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
