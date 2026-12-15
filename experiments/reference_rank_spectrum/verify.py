"""Audit the fixed-spectrum controls independently of the GPU evaluation script."""

import ast

import numpy as np

from experiments.lexical_order_ceiling.verify import ROOT, DIR as OLD, SPLITS, read, sha, summary, effect
from experiments.conditional_name_residual.verify import DIR as PILOT


DIR = ROOT/"docs/results/reference-rank-spectrum/results"
ARMS = ("native", "locked")
VARIANTS = ("base", "own", "reference", "own_before", "reference_before")


def check(split, phase="pilot"):
    p = DIR/f"spectrum-{phase}-{split}.json"
    old = OLD/f"cap-{split}.json"
    panel = PILOT/f"conditional-{phase}-{split}.json"
    m, b = read(p), read(old)
    assert m["commit"]=="7a9bf456193193c2517a2b8a16a9ffef47245c66" and m["branch"]=="research/reference-rank-spectrum"
    assert m["phase"]==phase and m["panel"]==read(panel)["panel"] and m["error"]<1e-4
    assert m["keys"]==[f"{a}_{k}" for a in ARMS for k in VARIANTS]
    for file in (p, old, panel):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for key in ("split", "queries", "photos", "classes", "coverage", "columns", "device", "seed",
                "bank", "anchors"):
        assert m[key]==b[key]
    for key, val in m["sources"].items():
        assert val==(b["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    script = "experiments/reference_rank_spectrum/study.py"
    assert {script, "tf_sbir/reference_rank_spectrum.py", "experiments/photo_preference_depth/paths.py",
            "tf_sbir/photo_preference_paths.py"}.issubset(m["sources"])
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as ref, \
            np.load(panel.with_suffix(".npz")) as prior:
        q, idx = a["class_id"], a["query_index"]
        for key in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(a[key], prior[key])
            np.testing.assert_array_equal(a[key], ref[key][idx])
        if phase=="pilot":
            assert (np.bincount(q)==32).all()
        for name in m["keys"]:
            x, saved = a[name], m["results"][name]
            summary(x, saved)
            assert len(x)==len(q)
            np.testing.assert_allclose(x[:, 5].mean(dtype=float), saved["win"])
            print(split, name, "AP P win", np.round([*saved["ap_p"], 100*saved["win"]], 5),
                  "top10 misses", saved["source"], saved["misses"])
        for arm in ARMS:
            for name in ("base", "own"):
                key = arm+"_"+name
                diff = abs(a[key][:, :2]-ref[key.replace("_own", "_original")][idx, :2])
                print("replay", key, diff.mean(0), diff.max(0))
                assert diff.mean(0).max()<2e-5 and diff.max()<.010001
            for name in VARIANTS[1:]:
                profile = m["profiles"][arm+"_"+name]
                assert 0<profile[0]<1 and 601**-.5<=profile[1]<=1
                assert (profile[2]<1e-10 if name.startswith("reference") else profile[2]>1e-3)
                print(arm, name, "max A std", np.round(profile, 6))
            z = [a[arm+"_"+k].astype(float) for k in VARIANTS]
            after, before = z[2]-z[1], z[4]-z[3]
            for col, field in ((0, "AP"), (5, "win")):
                print(arm, field, "remove specific after", effect(after[:, col], q),
                      "before", effect(before[:, col], q), "interaction", effect(after[:, col]-before[:, col], q))
            for label, select in (("miss", lambda v:v[:, 1]==0), ("source", lambda v:v[:, -2]<11)):
                start, stop = map(select, z[1:3])
                print(arm, label, "new lost", int((stop & ~start).sum()), int((start & ~stop).sum()),
                      "change", effect(stop.astype(float)-start, q))
    return m["results"]


def decide(rows):
    def both(stat):
        return all(stat(r["locked_reference"], r["locked_own"]) for r in rows)
    gate = dict(above=both(lambda a, b:a["ap_p"][0]>75), AP=both(lambda a, b:a["ap_p"][0]>b["ap_p"][0]),
                win=both(lambda a, b:a["win"]>b["win"]),
                hits=sum(r["locked_reference"]["source"]-r["locked_own"]["source"] for r in rows)>=0)
    print("gate", gate, "pass", all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
