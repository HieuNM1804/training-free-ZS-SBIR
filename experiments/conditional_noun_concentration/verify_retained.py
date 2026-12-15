"""Check source agreement identities and the pre-specified pilot decision."""

import ast
import numpy as np

from experiments.conditional_noun_concentration.verify import DIR, ROOT, SPLITS, read, sha, effect, summary
from experiments.word_spatial_agreement.verify_condition import DIR as PREVIOUS


def verify(split,phase="pilot"):
    file = DIR/f"retained-{phase}-{split}.npz"
    full = DIR/f"collision-{split}.npz"
    ref = PREVIOUS/f"condition-{phase}-{split}.npz"
    m,b,refmeta = [read(p.with_suffix(".json")) for p in (file,full,ref)]
    for meta,f in zip((m,b,refmeta),(file,full,ref),strict=True):
        assert sha(f)==meta["npz_sha256"]
    assert m["commit"]=="856c332d6601b8e06d3d4073b0877ff841218eca"
    assert max(m["errors"])<1e-9 and m["panel"]==refmeta["panel"] and m["phase"]==phase
    for key in ("seed","bank","anchors","branch","coverage","device","tensors","encoder_commit",
                "queries","photos","classes","split","laws"):
        assert m[key]==b[key]
    assert m["keys"]==["own","retained","moved","sketch","intersection","bhattacharyya","second",
                      "spectrum","scrambled","independent","energy"]
    assert m["fields"]==["collision","retained","joint","y_norm","affinity","shift","relative","sketch_overlap"]
    script = "experiments/conditional_noun_concentration/retained.py"
    module = "tf_sbir/retained_name_mass.py"
    assert m["sources"]=={**b["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="PLAN"]
    assert m["design"]==plan
    with np.load(file) as a,np.load(full) as f,np.load(ref) as p:
        ids,c = a["query_index"],a["class_id"]
        for key in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[key],f[key][ids])
            np.testing.assert_array_equal(a[key],p[key])
        z = {k:a[k].astype(float) for k in m["keys"]}
        for k,x in z.items():
            saved = m["results"][k]
            summary(x,saved)
            assert len(x)==len(ids) and np.isfinite(x).all()
            np.testing.assert_allclose(x[:,5].mean(),saved["win"])
            print(split,k,"AP/P/win",np.round([*saved["ap_p"],100*saved["win"]],5),saved["source"],saved["misses"])
        for key,tag in (("own","own"),("second","replicate"),("energy","photo_only")):
            delta = abs(z[key][:,:2]-f[tag][ids,:2])
            print(split,key,"replay",delta.mean(0),delta.max(0))
            assert delta.mean(0).max()<2e-5 and delta.max()<.010001
            np.testing.assert_array_equal(z[key][:,-2]<11,f[tag][ids,7]<11)
        collision,keep,w,cy,bc,shift,r,s = a["direct"].astype(float).T
        np.testing.assert_allclose(keep+shift,1,atol=1e-6)
        np.testing.assert_allclose(collision/cy,r,rtol=2e-6)
        np.testing.assert_allclose(w,f["w"][ids,2],atol=2e-6)
        for k,ratio in (("retained",keep),("moved",shift),("bhattacharyya",bc),("sketch",s),
                        ("second",collision),("energy",cy)):
            np.testing.assert_allclose(z[k][:,2],ratio*z["own"][:,2],atol=2e-6)
        print(split,"source means",a["direct"].mean(0,dtype=float))
        for key in ("own","spectrum","scrambled","sketch","bhattacharyya","moved"):
            diff = z["retained"]-z[key]
            print(split,"vs",key,"AP",effect(diff[:,0],c),"win",effect(diff[:,5],c))
    return m["results"]


def decide(rows):
    def avg(k):
        return np.mean([r[k]["ap_p"][0] for r in rows])
    v = "retained"
    misses = sum(r[v]["misses"]-r["own"]["misses"] for r in rows)
    gate = dict(above=all(r[v]["ap_p"][0]>75 for r in rows),miss=misses<=0,
                win=sum(r[v]["win"]-r["own"]["win"] for r in rows)>0)
    for k in ("own","spectrum","scrambled","sketch"):
        gate[k] = avg(v)>avg(k)
    print("dAP",avg(v)-avg("own"),"extra misses",misses)
    print("full gate",{k:bool(v) for k,v in gate.items()},"pass",all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([verify(s) for s in SPLITS[:2]])
