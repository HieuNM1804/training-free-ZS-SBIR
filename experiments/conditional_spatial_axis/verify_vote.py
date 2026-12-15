"""Recheck the expected score under random word assignments and mass-preserving votes."""

import ast
import numpy as np

from experiments.conditional_spatial_axis.verify import (
    ARMS, DIR, INDEX, ROOT, SPLITS, effect, read, sha, summary)

KEYS = ("own","axis","vote","reverse","sketch","shuffled","uniform","permutation_mean","photo","raw")


def check(split):
    path = DIR/f"vote-pilot-{split}.npz"
    prior = DIR/f"axis-pilot-{split}.npz"
    geometry = INDEX/f"parts-{split}.npz"
    m, earlier, geom = [read(t.with_suffix(".json")) for t in (path,prior,geometry)]
    for f,meta in ((path,m),(prior,earlier),(geometry,geom)):
        assert sha(f)==meta["npz_sha256"]
    for name in ("branch","panel","phase","split","tensors","encoder_commit","columns","laws","seed",
                 "classes","queries","photos","device","coverage","anchors","bank"):
        assert m[name]==earlier[name], name
    assert m["commit"]=="480ad1b4a414d0e5e8595881c00f15954031ca7c"
    assert m["phase"]=="pilot" and max(m["errors"])<2e-6
    assert m["keys"]==[a+"_"+k for a in ARMS for k in KEYS]
    script = "experiments/conditional_spatial_axis/vote.py"
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="PLAN"]
    assert m["test"]==plan
    assert {script, "tf_sbir/spatial_word_vote.py","tf_sbir/conditional_spatial_axis.py"}.issubset(m["sources"])
    for k,v in m["sources"].items():
        assert v==(earlier["sources"]["checkpoint"] if k=="checkpoint" else sha(ROOT/k)), k
    with np.load(path) as a,np.load(prior) as last,np.load(geometry) as ctr:
        ids, c = a["query_index"],a["class_id"]
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],last[k])
            np.testing.assert_array_equal(a[k],ctr[k][ids])
        e = a["energy"].astype(float)
        np.testing.assert_allclose(e,ctr["energy"][ids,0],atol=1e-6)
        change,var,w,photo,uniform,tv = a["diagnostics"].T
        assert (var>=0).all() and (abs(change)<=tv+1e-7).all() and (photo<=e+1e-6).all()
        print(split,"mean raw change/abs/SD/TV",np.mean(change),np.mean(abs(change)),np.mean(np.sqrt(var)),np.mean(tv))
        for arm in ARMS:
            z = {key:a[arm+"_"+key].astype(float) for key in KEYS}
            for key,x in z.items():
                saved = m["results"][arm+"_"+key]
                summary(x,saved)
                assert np.isfinite(x).all()
                np.testing.assert_allclose(x[:,5].mean(),saved["win"])
                print(split,arm,key,np.round([*saved["ap_p"],saved["win"]*100],5),saved["source"],saved["misses"])
            for k,t in (("own","own"),("axis","axis"),("raw","along")):
                prior_rows = last[arm+"_"+t]
                drift = np.abs(z[k][:,:2]-prior_rows[:,:2])
                print("replay",k,drift.mean(0),drift.max(0))
                assert drift.mean(0).max()<2e-5 and drift.max()<.010001
                np.testing.assert_array_equal(z[k][:,-2]<11,prior_rows[:,-2]<11)
            scores = {k:v[:,2] for k,v in z.items()}
            base = scores["own"]
            np.testing.assert_allclose(scores["vote"]-base, scores["raw"]-scores["photo"],atol=2e-6)
            np.testing.assert_allclose(scores["vote"]+scores["reverse"],2*base,atol=2e-6)
            np.testing.assert_allclose(scores["axis"]-scores["permutation_mean"],
                                       1.5*(scores["uniform"]-base),atol=2e-6)
            if arm=="locked":
                np.testing.assert_allclose(scores["vote"],base*(1+change/w),atol=2e-6)
                np.testing.assert_allclose(scores["photo"],base*(1+photo),atol=2e-6)
                np.testing.assert_allclose(scores["permutation_mean"],base*(1+1.5*uniform-.5*e),atol=2e-6)
            for k in ("own","axis","shuffled","reverse","uniform","permutation_mean"):
                diff = z["vote"]-z[k]
                print(split,arm,"vote vs",k,effect(diff[:,0],c),effect(diff[:,5],c))
    return m["results"]


def decide(rows):
    def mean(key,field):
        return np.mean([r["locked_"+key]["ap_p"][0] if field=="ap" else r["locked_"+key][field] for r in rows])
    gate = dict(above=all(r["locked_vote"]["ap_p"][0]>75 for r in rows),
                hit=mean("vote","source")>=mean("own","source"))
    for field,keys in (("ap",("own","shuffled","axis")),("win",("own","shuffled","reverse"))):
        for k in keys:
            gate[field+"_"+k] = mean("vote",field)>mean(k,field)
    print("change AP",mean("vote","ap")-mean("own","ap"),"win",100*(mean("vote","win")-mean("own","win")))
    print("full gate",{k:bool(v) for k,v in gate.items()},"pass",all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
