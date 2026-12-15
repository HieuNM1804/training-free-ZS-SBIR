"""Verify the counterfactual opponent sets at the same source decisions."""

import ast

import numpy as np

from experiments.conditional_name_residual.verify import DIR, ROOT, SPLITS, effect, read, sha

METHODS = ("base", "whole", "uniform", "whole_centered", "conditional", "centered", "outside")
GROUPS = ("all", "different", "redraw", "self")


def check(split):
    p, previous = DIR/f"selection-full-{split}.json", DIR/f"margin-full-{split}.json"
    meta, old = read(p), read(previous)
    assert meta["commit"]=="543974a48e17bc037dd6b61d87070f4c00cb2f22"
    assert tuple(meta["groups"])==GROUPS and tuple(meta["methods"])==METHODS
    for path in (p, previous):
        assert sha(path.with_suffix(".npz"))==read(path)["npz_sha256"]
    for key in ("split", "branch", "phase", "k", "photos", "queries", "panel", "classes", "coverage",
                "device", "seed", "bank", "anchors"):
        assert meta[key]==old[key]
    for k, value in meta["sources"].items():
        assert value==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    src = "experiments/conditional_name_residual/selection.py"
    assert {src, "tf_sbir/name_selection_audit.py"}.issubset(meta["sources"])
    tree = ast.parse((ROOT/src).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==meta["plan"]
    with np.load(p.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        index, labels = a["source_id"], a["class_id"]
        n = np.bincount(index)[index]
        np.testing.assert_array_equal(a["counts"][:, 0], np.bincount(labels)[labels]-n)
        np.testing.assert_array_equal(a["counts"][:, 1], n-1)
        z = a["outcomes"]
        assert z.shape==(len(index), len(GROUPS), len(METHODS)) and np.isfinite(z).all()
        assert z.min()>=-1e-9 and z.max()<=1+1e-9
        assert (z[n==1, 2]==0).all()
        for j, key in ((0, "base"), (1, "whole"), (6, "context")):
            expected = b["margins"][:, :, 1+old["fields"].index(key)]
            diff = abs(z[:, (0, 3), j]-expected[:, (0, 2)])
            print(split, key, "fractional vs original", diff.max(0), diff.mean(0))
            assert diff[:, 0].max()<1e-9 and diff[:, 1].mean()<1e-4
        active = (a["counts"]>0).all(1)
        assert active.sum()==meta["common"]
        q, rows = labels[active], z[active]
        np.testing.assert_allclose(rows.mean(0), meta["results"], atol=1e-10)
        print(split, "common", len(q), "classes", len(np.unique(q)))
        for group, row in zip(GROUPS, rows.mean(0), strict=True):
            print(split, group, "means", np.round(100*row, 6))
        delta = rows[:, :, -1]-rows[:, :, 1]
        total = delta[:, 3]-delta[:, 0]
        parts = np.diff(delta, axis=1)
        np.testing.assert_allclose(total, parts.sum(1), atol=1e-12)
        for j, name in enumerate(("other sources", "source change", "drawing")):
            print(split, name, "change", effect(parts[:, j], q))
        for j, group in enumerate(GROUPS):
            print(split, group, "vs whole", effect(delta[:, j], q),
                  "vs centered whole", effect(rows[:, j, 6]-rows[:, j, 3], q))
        print(split, "total", effect(total, q), "common minus half", effect(parts[:, 0]-.5*total, q),
              "share", parts[:, 0].mean()/total.mean())
        return bool(total.mean()<0 and parts[:, 0].mean()<.5*total.mean()), bool(
            rows[:, 3, 6].mean()>=rows[:, 3, 3].mean())


if __name__=="__main__":
    print("majority and uniform explanation", [check(s) for s in SPLITS[:2]])
