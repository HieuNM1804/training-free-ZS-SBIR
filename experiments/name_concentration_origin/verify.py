"""Reconstruct the paired domain differences and the hard-opponent crossover from raw rows."""

import ast

import numpy as np

from experiments.conditional_name_residual.verify import DIR as OLD, ROOT, SPLITS, read, sha, effect


DIR = ROOT/"docs/results/name-concentration-origin/results"
FACTORS = ("spread", "gap", "rest")
PAIRS = ("native", "drawing_prompt", "photo_prompt", "crossed", "locked")
GROUPS = ("all", "different", "redraw", "self")


def describe(label, effects):
    for name, col in zip(("affinity", "win"), effects.transpose(1, 0, 2), strict=True):
        print(label, name, np.round(100*col.mean(0), 6))


def check(split):
    p, reference = DIR/f"factors-full-{split}.json", OLD/f"selection-full-{split}.json"
    m, old = read(p), read(reference)
    assert m["branch"]=="research/name-concentration-origin" and m["commit"]=="dc87e88d55d427583c31185d790a3d97eeb1a699"
    assert tuple(m["factors"])==FACTORS and tuple(m["pairs"])==PAIRS and tuple(m["groups"])==GROUPS
    assert m["metrics"]==["root_affinity", "win"]
    for f in (p, reference):
        assert sha(f.with_suffix(".npz"))==read(f)["npz_sha256"]
    for key in ("split", "phase", "k", "photos", "queries", "panel", "classes", "coverage", "device",
                "seed", "bank", "anchors", "common"):
        assert m[key]==old[key]
    code = "experiments/name_concentration_origin/study.py"
    assert {code, "tf_sbir/name_concentration_origin.py", "tf_sbir/name_selection_audit.py"}.issubset(m["sources"])
    for k, h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/code).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as ref:
        for key in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[key], ref[key])
        labels, ok = a["class_id"], a["valid"]
        np.testing.assert_array_equal(ok, (ref["counts"]>0).all(1))
        paired, chosen, values = a["paired"], a["selected"], a["levels"]
        assert paired.shape==(len(labels), 5, 2, 4) and chosen.shape==(len(labels), 4, 2, 4)
        assert values.shape==(len(labels), 5, 2, 3) and np.isfinite(values).all()
        for data, rows, key in ((paired, paired, "paired"), (chosen, chosen[ok], "selected")):
            assert np.isfinite(data).all()
            np.testing.assert_allclose(data[..., 0], data[..., 1:].sum(-1), atol=1e-10)
            np.testing.assert_allclose(rows.mean(0), m[key], atol=1e-10)
        np.testing.assert_allclose(values.mean(0), m["levels"], atol=1e-10)
        np.testing.assert_allclose(values[:, :, 0, 0]-values[:, :, 1, 0], paired[:, :, 0, 0], atol=1e-10)
        np.testing.assert_allclose(.5*np.sign(paired[:, :, 0, 0]), paired[:, :, 1, 0], atol=1e-10)
        np.testing.assert_allclose(values[:, 0, 0], values[:, 1, 0])
        np.testing.assert_allclose(values[:, 0, 1], values[:, 2, 1])
        np.testing.assert_allclose(values[:, 1, 1], values[:, 3, 1])
        np.testing.assert_allclose(values[:, 2, 0], values[:, 3, 0])
        err = abs(chosen[ok, :, 1, 0]+.5-ref["outcomes"][ok, :, 2])
        print(split, "root win replay", err.max(0), err.mean(0))
        assert err.mean(0).max()<1e-8 and err.max()<1e-5
        for j, name in enumerate(PAIRS):
            print(split, name, "level sketch photo", np.round(values[:, j].mean(0).flatten(), 5))
            describe(name, paired[:, j])
            print(split, name, "affinity change", effect(paired[:, j, 0, 0], labels))
        for j, name in enumerate(GROUPS):
            describe(name, chosen[ok, j])
        delta = chosen[ok, 3]-chosen[ok, 0]
        describe(split+" self minus all", delta)
        d, domain = delta[:, 1], paired[:, 0, 0]
        for group, rows, q in (("hard", d, labels[ok]), ("native", domain, labels)):
            sign = np.sign(rows[:, 0].mean())
            for j, tag in enumerate(("total", *FACTORS)):
                print(split, group, tag, effect(rows[:, j], q))
            print(split, group, "gap beyond half", effect(sign*(rows[:, 2]-.5*rows[:, 0]), q),
                  "share", rows[:, 2].mean()/rows[:, 0].mean())
        native = domain[:, 0].mean()
        return (bool(d[:, 2].mean()>.5*d[:, 0].mean()>0), bool(domain[:, 2].mean()/native>.5),
                bool((paired[:, 1:3, 0, 0].mean(0)*native>0).all()))


if __name__=="__main__":
    print("gap majority for head and native, same direction under both templates",
          [check(s) for s in SPLITS[:2]])
