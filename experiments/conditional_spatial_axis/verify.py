"""Audit angular control from scores, mean metrics and the old pixel replay."""

import ast

import numpy as np

from experiments.word_spatial_agreement.verify_condition import (
    ROOT, SPLITS, read, sha, effect, summary, DIR as PREVIOUS)

INDEX = ROOT/"docs/results/spatial-evidence-crossover/results"
DIR = ROOT/"docs/results/conditional-spatial-axis/results"
KEYS = ("own","axis","axis_reversed","along","isotropic","shuffled","marginal","energy","ring")
ARMS = ("native","locked")


def check(split):
    path = DIR/f"axis-pilot-{split}.npz"
    pilot = PREVIOUS/f"condition-pilot-{split}.npz"
    geometry = INDEX/f"parts-{split}.npz"
    m, old, prior = [read(v.with_suffix(".json")) for v in (path,pilot,geometry)]
    for file,meta in ((path,m),(pilot,old),(geometry,prior)):
        assert sha(file)==meta["npz_sha256"]
    assert m["commit"]=="3fe969d2fe5d67acd8dcee35525289acabdb425f"
    assert m["branch"]=="research/conditional-spatial-axis"
    assert m["phase"]=="pilot" and max(m["errors"])<2e-6
    assert m["keys"]==[a+"_"+k for a in ARMS for k in KEYS]
    for key in ("classes","split","seed","bank","coverage","queries","photos","anchors","device"):
        assert m[key]==old[key]==prior[key]
    for key in ("columns","panel"):
        assert m[key]==old[key]
    for key in ("tensors","encoder_commit","laws","plan"):
        assert m[key]==prior[key]
    for key,digest in m["sources"].items():
        assert digest==(old["sources"]["checkpoint"] if key=="checkpoint" else sha(ROOT/key)), key
    script = "experiments/conditional_spatial_axis/study.py"
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="PLAN"]
    assert m["test"]==plan and {script,"tf_sbir/conditional_spatial_axis.py"}.issubset(m["sources"])
    with np.load(path) as a, np.load(pilot) as p, np.load(geometry) as b:
        ids, c = a["query_index"], a["class_id"]
        for k in ("source_id","query_index","class_id"):
            np.testing.assert_array_equal(a[k],p[k])
            np.testing.assert_array_equal(a[k],b[k][ids])
        assert (np.bincount(c)==32).all()
        for arm in ARMS:
            z = {k:a[arm+"_"+k].astype(float) for k in KEYS}
            for k,v in z.items():
                saved = m["results"][arm+"_"+k]
                assert np.isfinite(v).all()
                summary(v,saved)
                np.testing.assert_allclose(v[:,5].mean(),saved["win"])
                print(split,arm,k,np.round([*saved["ap_p"],100*saved["win"]],5),saved["source"],saved["misses"])
            delta = abs(z["own"][:,:2]-p[arm+"_own"][:,:2])
            assert delta.mean(0).max()<2e-5 and delta.max()<.010001
            np.testing.assert_array_equal(z["own"][:,-2]<11,p[arm+"_own"][:,-2]<11)
            s = {k:v[:,2] for k,v in z.items()}
            w = s["own"]
            np.testing.assert_allclose(s["axis"]+s["axis_reversed"],2*w,atol=2e-6)
            np.testing.assert_allclose(s["axis"]-w,1.5*(s["along"]-s["isotropic"]),atol=2e-6)
            np.testing.assert_allclose(s["isotropic"],w*(1+b["energy"][ids,0]/3),atol=2e-6)
            for k,t in (("energy","energy"),("ring","residual")):
                np.testing.assert_allclose(s[k],w*(1+b[t][ids,0]),atol=2e-6)
            for k in KEYS:
                assert (w*s[k]>=0).all() and (abs(s[k])<=2*abs(w)+2e-6).all()
                if k=="axis":
                    continue
                d = z["axis"]-z[k]
                new = z["axis"][:,-2]<11
                base = z[k][:,-2]<11
                print(split,arm,"vs",k,effect(d[:,0],c),effect(d[:,5],c),
                      "new lost",int((new&~base).sum()),int((~new&base).sum()))
            first = z["own"][:,-2]>=11
            found = (z["axis"][:,-2]<11)&first
            print(split,arm,"axis added",found.sum(),"also found",
                  {k:int((found&(v[:,-2]<11)).sum()) for k,v in z.items()})
    return m["results"]


def decide(rows):
    def mean(key,field):
        return np.mean([r["locked_"+key]["ap_p"][0] if field=="ap" else r["locked_"+key][field] for r in rows])
    gate = dict(above=all(r["locked_axis"]["ap_p"][0]>75 for r in rows),
                hit=mean("axis","source")>=mean("own","source"))
    for field,keys in (("ap",("own","shuffled","marginal")),("win",("own","shuffled","axis_reversed"))):
        for k in keys:
            gate[field+"_"+k] = mean("axis",field)>mean(k,field)
    print("change AP",mean("axis","ap")-mean("own","ap"),"win",100*(mean("axis","win")-mean("own","win")))
    print("full gate",{k:bool(v) for k,v in gate.items()},"pass",all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
