"""Recompute both stages of attribution, replay official metrics and the overlap panel."""

import ast

import numpy as np

from experiments.photo_preference_depth.verify import DIR, ROOT, SPLITS, read, sha, summary, ci

CORNERS = ("00", "10", "01", "11")
EDGES = (("00", "10"), ("01", "11"), ("00", "01"), ("10", "11"))
KEYS = CORNERS+tuple(x+y for a, b in EDGES for x, y in ((a, b), (b, a)))
METRICS = ("repeat", "cross_locked", "same_locked", "source", "donor", "source_minus_donor",
           "selected_final_A", "cross_G", "cross_W")


def decompose(x):
    """x is [units, conditions]. Independent numpy reconstruction of two crossed swaps."""
    all_rows = dict(zip(KEYS, x.T, strict=True))
    increments = []
    for a, b in EDGES:
        total, difference = all_rows[b]-all_rows[a], all_rows[b+a]-all_rows[a+b]
        increments.append(np.stack([(total+difference)/2, (total-difference)/2], 1))
    parts = np.stack(increments, 1).reshape(len(x), 2, 2, 2).mean(axis=2)
    np.testing.assert_allclose(parts.sum((1, 2)), x[:, 3]-x[:, 0], atol=1e-10)
    np.testing.assert_allclose(parts[:, 0].sum(1), (x[:, 1]-x[:, 0]+x[:, 3]-x[:, 2])/2, atol=1e-10)
    return parts


def report(label, x, weights):
    p = decompose(x)
    z = np.average(p, axis=0, weights=weights)
    effect = x[:, 3]-x[:, 0]
    order, mass = p.sum(1).T
    print(label, "endpoints", np.round(np.average(x[:, :4], axis=0, weights=weights), 6),
          "net", ci(effect, weights), "parts", np.round(z.ravel(), 6))
    print(label, "order", ci(order, weights), "mass", ci(mass, weights),
          "order - half", ci(order-effect/2, weights), "interaction",
          ci(x[:, 3]-x[:, 2]-x[:, 1]+x[:, 0], weights))


def check(s):
    path, old = DIR/f"paths-{s}.json", DIR/f"depth-{s}.json"
    meta, ref = read(path), read(old)
    assert meta["commit"]=="77d983f988f39e7aafeb3d954fd57747aa4eb9e6" and meta["error"]<1e-4
    for file in (path, old):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for key in ("split", "queries", "photos", "classes", "coverage", "seed", "branch", "device",
                "k", "anchors", "bank"):
        assert meta[key]==ref[key]
    script = "experiments/photo_preference_depth/paths.py"
    assert {script, "tf_sbir/photo_preference_paths.py", "tf_sbir/photo_preference_depth.py"}.issubset(meta["sources"])
    for key, value in meta["sources"].items():
        assert value==(ref["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert meta["plan"]==plan and tuple(meta["keys"])==KEYS and tuple(meta["corners"])==CORNERS
    assert tuple(map(tuple, meta["edges"]))==EDGES and tuple(meta["metrics"])==METRICS
    assert meta["columns"]==["AP", "P", "source", "same", "other", "win", "within_rank", "full_rank", "class_top"]
    print(s, "endpoint error", meta["error"])
    with np.load(path.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for key in ("query_index", "source_id", "class_id", "pairs"):
            np.testing.assert_array_equal(a[key], b[key])
        assert all(np.isfinite(a[k]).all() for k in a.files)
        labels, pairs = a["class_id"], a["pairs"]
        n = np.bincount(labels)
        assert a["metrics"].shape==(len(n), len(KEYS), len(METRICS))
        assert a["average"].shape==(len(n), 2, 4)
        assert a["average"].min()>=601**-.5 and a["average"].max()<=1+1e-7
        np.testing.assert_allclose(a["native"][:, 0], a["reflected"][:, 0], atol=1e-10)
        np.testing.assert_allclose(a["native"][:, -1], b["fixed"][:, 3, 7], atol=1e-5)
        np.testing.assert_allclose(a["reflected"][:, -1], b["reflected"][:, 3], atol=1e-5)
        np.testing.assert_allclose(a["average"][:, 0, -1], b["photo"][:, -1, 0], atol=1e-5)
        metrics = a["metrics"]
        np.testing.assert_allclose(metrics[..., 5], metrics[..., 3]-metrics[..., 4], atol=1e-10)
        np.testing.assert_allclose(metrics[:, 3, 6], a["reflected"][:, 3], atol=1e-10)
        for j, k in ((0, 0), (1, 4), (2, 9), (3, 5), (4, 8), (7, 3), (8, 2)):
            np.testing.assert_allclose(metrics[:, 3, j], b["fixed"][:, 3, k], atol=1e-5)
        error = np.abs(a["11"][:, :2]-b["original"][:, :2])
        assert error.max()<.010001 and error.mean(0).max()<2e-5
        for key in ("native", "reflected"):
            levels = a[key]
            total = levels[:, 3]-levels[:, 0]
            direct = (levels[:, 1]-levels[:, 0]+levels[:, 3]-levels[:, 2])/2
            print(key, "A head minus class", np.round(np.average(levels, weights=n, axis=0), 6),
                  "net", ci(total, n), "direct", ci(direct, n), "MLP", ci(total-direct, n),
                  "direct minus half", ci(direct-.5*total, n))
        outcomes = []
        for key in KEYS:
            x, saved = a[key], meta["results"][key]
            summary(x, saved)
            assert len(x)==meta["queries"] and abs(x[:, 5].mean(dtype=float)-saved["win"])<1e-10
            fields = np.column_stack((x[:, 0], x[:, 1], x[:, 5], x[:, 1]==0, x[:, -2]<11))
            means = np.stack([fields[labels==c].mean(0, dtype=float) for c in range(len(n))])
            np.testing.assert_allclose(np.average(means, axis=0, weights=n), fields.mean(0, dtype=float), atol=1e-12)
            outcomes.append(means)
            print(s, key, "AP P W", np.round(np.average(means, weights=n, axis=0)[:3]*100, 5),
                  "miss/hits", saved["misses"], saved["source"])
        panel = np.stack(outcomes, 1)
        for j, key in enumerate(("AP", "P", "win", "miss", "top10")):
            report(key, 100*panel[:, :, j], n)
        for j, key in enumerate(METRICS):
            report(key, metrics[:, :, j], pairs if j in (0, 1, 7, 8) else n)


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
