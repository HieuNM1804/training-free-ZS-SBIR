"""Check the locked endpoints, report all factorial terms and recompute additive effects."""

import ast
from itertools import permutations

import numpy as np

from experiments.name_concentration_origin.verify import (
    DIR, FACTORS, ROOT, SPLITS, effect, read, sha)
from experiments.static_patch_read.verify import DIR as STATIC, summary


def partition(values):
    phi = np.zeros((4, *values.shape[1:]), dtype=float)
    for order in permutations(range(4)):
        start = 0
        for j in order:
            end = start | (1<<j)
            phi[j] += (values[end]-values[start])/24
            start = end
    np.testing.assert_allclose(phi.sum(0), values[15]-values[0], atol=1e-10)
    return phi


def check(s):
    f = DIR/f"intervene-pilot-{s}.json"
    ref, full = STATIC/f"full-{s}.json", DIR/f"factors-full-{s}.json"
    m, old, original = map(read, (f, ref, full))
    assert m["commit"]=="f8dc07b8854e5f218b85ee9148249fcdea328a63" and m["phase"]=="pilot"
    for path in (f, ref, full):
        assert sha(path.with_suffix(".npz"))==read(path)["npz_sha256"]
    for key in ("split", "branch", "queries", "photos", "classes", "seed", "device", "anchors", "bank", "coverage"):
        assert m[key]==original[key]
    assert tuple(m["factors"])==(*FACTORS, "order") and m["columns"]==old["columns"]
    assert m["keys"]==[f"arm{i:02}" for i in range(16)]
    code = "experiments/name_concentration_origin/intervene.py"
    assert {code, "tf_sbir/name_concentration_intervention.py", "tf_sbir/name_concentration_origin.py"}.issubset(m["sources"])
    for k, h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/code).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(f.with_suffix(".npz")) as a, np.load(ref.with_suffix(".npz")) as b, np.load(
            full.with_suffix(".npz")) as c:
        ids = np.flatnonzero(b["pilot"])
        assert len(ids)==m["panel"]
        for k in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(a[k], b[k][ids])
            np.testing.assert_array_equal(a[k], c[k][ids])
        q = a["class_id"]
        err = abs(a["arm15"][:, :2]-b["combined_static"][ids, :2])
        assert err.mean()<2e-5 and err.max()<.010001
        np.testing.assert_array_equal(a["arm15"][:, 1]==0, b["combined_static"][ids, 1]==0)
        levels = a["concentration"]
        assert levels.shape==(len(q), 16) and np.isfinite(levels).all()
        assert (levels>0).all() and (levels<=1+1e-6).all()
        np.testing.assert_allclose(levels[:, :8], levels[:, 8:], atol=3e-6)
        np.testing.assert_allclose(levels[:, [0, 15]], c["levels"][ids][:, [0, 4], 0, 0], atol=1e-5)
        assert a["ties"].shape==(len(q), 2) and a["ties"].min()>=0
        print(s, "rows with ties", (a["ties"]>0).sum(0), "source photo affinity", c["levels"][ids, 4, 1, 0].mean())
        values = []
        for j, key in enumerate(m["keys"]):
            z = a[key]
            summary(z, m["results"][key])
            np.testing.assert_allclose(z[:, 5].mean(dtype=float), m["results"][key]["win"])
            row = np.column_stack((levels[:, j], z[:, 0], z[:, 1], z[:, 5], z[:, 1]==0, z[:, -2]<11))
            print(s, key, "A AP P win miss source", np.round(100*row.mean(0), 6))
            values.append(row)
        rows = np.stack(values)
        phi = partition(rows)
        for name, val in zip([*m["factors"], "together"], [*phi, rows[-1]-rows[0]], strict=True):
            print(s, name, "A AP P win miss source", np.round(val.mean(0)*100, 5))
            print(s, name, "effects", *(effect(val[:, j], q) for j in (0, 1, 3, 4)))
        half = phi[0, :, 1]-.5*(rows[15, :, 1]-rows[0, :, 1])
        print(s, "AP beyond half", effect(half, q))
        return (bool((phi[0].mean(0)[[0, 1, 3]]>0).all()),
                bool(rows[15, :, 1].mean()>rows[0, :, 1].mean() and half.mean()>0))


if __name__=="__main__":
    print("positive A AP win and majority AP", [check(s) for s in SPLITS[:2]])
