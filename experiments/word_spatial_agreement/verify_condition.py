"""Audit the conditional and joint spatial controls independently of the GPU evaluation script."""

import ast

import numpy as np

from experiments.lexical_order_ceiling.verify import ROOT, DIR as OLD, SPLITS, read, sha, summary, effect
from experiments.conditional_name_residual.verify import DIR as PILOT


DIR = ROOT/"docs/results/word-spatial-agreement/results"
ARMS = ("native", "locked")
VARIANTS = ("base", "own", "shared", "joint", "conditional", "opposite", "outside", "wrong_word")


def check(split, phase="pilot"):
    p = DIR/f"condition-{phase}-{split}.json"
    old = OLD/f"cap-{split}.json"
    panel = PILOT/f"conditional-{phase}-{split}.json"
    m, b = read(p), read(old)
    assert m["commit"]=="ad71e1dbb49fbbd7852ba583d45af7742465ba0c" and m["branch"]=="research/word-spatial-agreement"
    assert m["phase"]==phase and m["panel"]==read(panel)["panel"]
    assert m["keys"]==[f"{a}_{k}" for a in ARMS for k in VARIANTS]
    for file in (p, old, panel):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for key in ("split", "queries", "photos", "classes", "coverage", "columns", "device", "seed",
                "bank", "anchors"):
        assert m[key]==b[key]
    for key, val in m["sources"].items():
        assert val==(b["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    script = "experiments/word_spatial_agreement/condition.py"
    assert max(m["errors"])<2e-6 and 0<m["support"][0]<m["support"][1]<1
    print(split, "posterior diagnostics", m["errors"], m["support"])
    assert {script, "tf_sbir/conditional_word_spatial.py", "experiments/word_spatial_agreement/study.py", "tf_sbir/word_spatial_agreement.py", "tf_sbir/sketched_word_switch.py",
            "tf_sbir/word_switch_plane.py", "tf_sbir/patch_logit_evidence.py"}.issubset(m["sources"])
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    joint = DIR/f"spatial-pilot-{split}.npz"
    assert read(joint.with_suffix(".json"))["npz_sha256"]==sha(joint)
    with np.load(joint) as first, np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as ref, \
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
            z = {key:a[arm+"_"+key].astype(float) for key in VARIANTS}
            base = z["own"]
            for key in VARIANTS[2:]:
                x = z[key]
                assert np.all(abs(x[:, 2])<=2*abs(z["base"][:, 2])+1e-6)
                assert (x[:, 2]*base[:, 2]>=0).all()
            if phase=="pilot":
                np.testing.assert_array_equal(idx, first["query_index"])
                for tag, earlier in (("base", "base"), ("own", "own"), ("joint", "profile"), ("shared", "shared")):
                    err = abs(z[tag][:, :2]-first[arm+"_"+earlier][:, :2])
                    print("joint replay", arm, tag, err.mean(0), err.max(0))
                    assert err.mean(0).max()<2e-5 and err.max()<.010001
            actual = np.abs(base[:, 2])>1e-12
            weight = z["shared"][actual, 2]/(2*base[actual, 2])
            np.testing.assert_allclose(z["joint"][actual, 2], 2*weight*z["conditional"][actual, 2], atol=1e-7)
            np.testing.assert_allclose(base[actual, 2], weight*z["conditional"][actual, 2]+
                                       (1-weight)*z["opposite"][actual, 2], atol=1e-6)
            for key in ("own", "shared", "joint", "opposite", "outside", "wrong_word"):
                delta = z["conditional"]-z[key]
                print(arm, "conditional vs", key, "AP", effect(delta[:, 0], q),
                      "win", effect(delta[:, 5], q))
            for label, select in (("miss", lambda v:v[:, 1]==0), ("source", lambda v:v[:, -2]<11)):
                start, stop = map(select, (base, z["conditional"]))
                print(arm, label, "new lost", int((stop & ~start).sum()), int((start & ~stop).sum()),
                      "change", effect(stop.astype(float)-start, q))
    return m["results"]


def decide(rows):
    def mean(k, field):
        return np.mean([r["locked_"+k][field] for r in rows], axis=0)
    gate = dict(above=all(r["locked_conditional"]["ap_p"][0]>75 for r in rows),
                hits=sum(r["locked_conditional"]["source"]-r["locked_own"]["source"] for r in rows)>=0,
                mean_ap=bool(mean("conditional", "ap_p")[0]>max(mean(k, "ap_p")[0] for k in ("own", "joint"))))
    for k in ("own", "opposite", "wrong_word"):
        gate["win_"+k] = bool(mean("conditional", "win")>mean(k, "win"))
    print("gate", gate, "pass", all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
