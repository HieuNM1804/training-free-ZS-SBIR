"""Verify the identity and compare selection bias with and without balanced roles."""

import ast

import numpy as np

from experiments.conditional_name_residual.verify import DIR, ROOT, SPLITS, read, sha
from experiments.conditional_name_residual.verify_selection import METHODS, GROUPS

COLUMNS = ("direct", "balanced", "direction", "assignment", "both", "reverse", "shared")


def report(split, title, den, sums):
    rng = np.random.default_rng(42)
    index = rng.integers(len(den), size=(5000, len(den)))
    def rates(x):
        return np.concatenate((x.sum(0)[None], x[index].sum(1)), 0)
    r = rates(sums)/rates(den)[..., None, None]
    def ci(v):
        return np.round(100*np.r_[v[0], np.quantile(v[1:], [.025, .975])], 5)
    print(split, title, "mass", den.sum(0))
    for j, tag in enumerate(GROUPS):
        print(tag, "direct balanced skew assignment by method", np.round(100*r[0,j,:,:4], 5))
    d = r[:, :, -1]-r[:, :, 1]
    loss = d[:, 0, 0]-d[:, 3, 0]
    skew = -d[:, 3, 2]
    symmetric = d[:, 0, 1]-d[:, 3, 1]
    np.testing.assert_allclose(loss, skew+symmetric, atol=1e-10)
    for name, values in (("all", d[:, 0, 0]), ("direct", d[:, 3, 0]), ("balanced", d[:, 3, 1]),
                         ("assignment", d[:, 3, 3]), ("total loss", loss), ("direction loss", skew),
                         ("balanced loss", symmetric), ("skew minus half", skew-.5*loss),
                         ("balanced vs centered", r[:, 3, -1, 1]-r[:, 3, 3, 1])):
        print(split, title, name, ci(values))
    print(split, title, "share", skew[0]/loss[0], "U directional",
          ci(r[:, 3, 2, 2]), "e directional", ci(r[:, 3, -1, 2]))
    return bool(loss[0]>0 and skew[0]>.5*loss[0]), bool(d[0, 3, 1]>0)


def check(split):
    p, prior = DIR/f"direction-full-{split}.json", DIR/f"selection-full-{split}.json"
    m, prev = read(p), read(prior)
    assert m["commit"]=="9ace1d9f4f5c32a394f9f4899a490ae734c48587" and tuple(m["columns"])==COLUMNS
    assert m["weights"]==["drawing", "source"] and tuple(m["methods"])==METHODS and tuple(m["groups"])==GROUPS
    for path in (p, prior):
        assert sha(path.with_suffix(".npz"))==read(path)["npz_sha256"]
    for key in ("split", "branch", "phase", "k", "photos", "queries", "panel", "classes", "coverage",
                "device", "seed", "bank", "anchors", "common"):
        assert m[key]==prev[key]
    study = "experiments/conditional_name_residual/direction.py"
    assert {study, "tf_sbir/source_direction_audit.py", "tf_sbir/name_selection_audit.py"}.issubset(m["sources"])
    for k, h in m["sources"].items():
        assert h==(prev["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/study).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(p.with_suffix(".npz")) as a, np.load(prior.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        valid = (b["counts"]>0).all(1)
        np.testing.assert_array_equal(a["valid"], valid)
        labels, src = a["class_id"][valid], a["source_id"][valid]
        counts, sums = a["counts"], a["outcomes"]
        assert counts.shape==(len(m["classes"]), 2, 4) and sums.shape==(*counts.shape, 7, 7)
        assert np.isfinite(sums).all() and (counts>0).all()
        n = np.bincount(labels)
        expected = np.bincount(labels, weights=n[labels]-np.bincount(src)[src])
        np.testing.assert_allclose(counts[:, 0, 0], expected)
        unique = np.bincount(labels[np.unique(src, return_index=True)[1]])
        np.testing.assert_allclose(counts[:, 1, 0], unique*(unique-1))
        assert (counts[:, :, 1:]<=counts[:, :, :1]+1e-8).all()
        np.testing.assert_allclose(sums.sum(0)/counts.sum(0)[..., None, None], m["results"], atol=1e-10)
        z = sums/counts[..., None, None]
        assert np.abs(z).max()<=1+1e-10 and z[..., [0,1,3,4,5,6]].min()>=0
        np.testing.assert_allclose(z[..., 0], z[..., 1]+z[..., 2], atol=1e-10)
        np.testing.assert_allclose(z[..., 1], z[..., 4]+z[..., 6]/2, atol=1e-10)
        np.testing.assert_allclose(z[..., 4:].sum(-1), 1, atol=1e-10)
        np.testing.assert_allclose(z[:, :, 0, :, 2], 0, atol=1e-10)
        np.testing.assert_allclose(z[:, :, :, 2, 1], .5, atol=1e-10)
        return [report(split, key, counts[:, j], sums[:, j]) for j, key in enumerate(m["weights"])]


if __name__=="__main__":
    print("direction majority and restored advantage", [check(split) for split in SPLITS[:2]])
