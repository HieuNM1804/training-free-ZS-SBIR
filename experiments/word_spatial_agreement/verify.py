"""Audit the conditional spatial controls independently of the GPU evaluation script."""

import ast

import numpy as np

from experiments.lexical_order_ceiling.verify import ROOT, DIR as OLD, SPLITS, read, sha, summary, effect
from experiments.conditional_name_residual.verify import DIR as PILOT


DIR = ROOT/"docs/results/word-spatial-agreement/results"
ARMS = ("native", "locked")
VARIANTS = ("base", "own", "shared", "profile", "outside", "magnitude", "advance", "wrong_word")


def check(split, phase="pilot"):
    p = DIR/f"spatial-{phase}-{split}.json"
    old = OLD/f"cap-{split}.json"
    panel = PILOT/f"conditional-{phase}-{split}.json"
    m, b = read(p), read(old)
    assert m["commit"]=="6f6d99a6eff702f832fd038681088a3258f3a8c3" and m["branch"]=="research/word-spatial-agreement"
    assert m["phase"]==phase and m["panel"]==read(panel)["panel"]
    assert m["keys"]==[f"{a}_{k}" for a in ARMS for k in VARIANTS]
    for file in (p, old, panel):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for key in ("split", "queries", "photos", "classes", "coverage", "columns", "device", "seed",
                "bank", "anchors"):
        assert m[key]==b[key]
    for key, val in m["sources"].items():
        assert val==(b["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    script = "experiments/word_spatial_agreement/study.py"
    assert {script, "tf_sbir/word_spatial_agreement.py", "tf_sbir/sketched_word_switch.py",
            "tf_sbir/word_switch_plane.py", "tf_sbir/patch_logit_evidence.py"}.issubset(m["sources"])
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
            z = {key:a[arm+"_"+key].astype(float) for key in VARIANTS}
            base = z["own"]
            for key in VARIANTS[2:]:
                x = z[key]
                assert np.all(abs(x[:, 2])<=2*abs(base[:, 2])+1e-7)
                assert (x[:, 2]*base[:, 2]>=0).all()
            for key in ("own", "shared", "outside", "magnitude", "advance", "wrong_word"):
                delta = z["profile"]-z[key]
                print(arm, "profile vs", key, "AP", effect(delta[:, 0], q),
                      "win", effect(delta[:, 5], q))
            for label, select in (("miss", lambda v:v[:, 1]==0), ("source", lambda v:v[:, -2]<11)):
                start, stop = map(select, (base, z["profile"]))
                print(arm, label, "new lost", int((stop & ~start).sum()), int((start & ~stop).sum()),
                      "change", effect(stop.astype(float)-start, q))
    return m["results"]


def decide(rows):
    def mean(k, field):
        return np.mean([r["locked_"+k][field] for r in rows], axis=0)
    gate = dict(above=all(r["locked_profile"]["ap_p"][0]>75 for r in rows),
                hits=sum(r["locked_profile"]["source"]-r["locked_own"]["source"] for r in rows)>0,
                mean_ap=bool(mean("profile", "ap_p")[0]>=mean("own", "ap_p")[0]))
    for k in ("own", "shared", "magnitude", "advance", "wrong_word"):
        gate["win_"+k] = bool(mean("profile", "win")>mean(k, "win"))
    print("gate", gate, "pass", all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
