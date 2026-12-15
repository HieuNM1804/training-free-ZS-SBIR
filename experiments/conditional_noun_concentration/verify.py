"""Reconstruct the fixed-gallery and matched-overlap evidence."""

import ast
import numpy as np

from experiments.endpoint_rotation_average.verify import DIR as REVERSE
from experiments.conditional_spatial_axis.verify import ROOT, INDEX, SPLITS, read, sha, effect, summary
from experiments.word_spatial_agreement.verify_condition import DIR as PRIOR

DIR = ROOT/"docs/results/conditional-noun-concentration/results"


def check(split):
    path = DIR/f"collision-{split}.npz"
    previous = INDEX/f"probe-{split}.npz"
    reverse = REVERSE/f"donors-{split}.npz"
    reference = PRIOR/f"condition-full-{split}.npz"
    files = path,previous,reverse,reference
    m,b,c,d = [read(f.with_suffix(".json")) for f in files]
    for f,v in zip(files,(m,b,c,d),strict=True):
        assert sha(f)==v["npz_sha256"]
    assert m["commit"]=="de6cecf099c366c08dabd8f8770302cf9e0b7059"
    assert m["branch"]=="research/conditional-noun-concentration"
    for k in ("split","coverage","device","bank","anchors","classes","queries","photos","seed"):
        assert m[k]==b[k]==c[k]==d[k]
    for k in ("tensors","laws","encoder_commit","plan"):
        assert m[k]==b[k]==c[k]
    script = "experiments/conditional_noun_concentration/study.py"
    module = "tf_sbir/conditional_noun_concentration.py"
    assert m["sources"]=={**b["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
             and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN"]
    assert plan==m["design"] and max(m["errors"])<1e-8
    assert m["columns"]==[*d["columns"],"win_src","win_other","win_different"]
    assert m["match"]==["concentration","photo","relative","geometry"]
    assert m["fields"]==["count","coverage","span","gap","loggap","win","lower","upper"]
    assert m["groups"]==["all","sources","added"]
    assert m["keys"]==["w","concentration","photo","relative","geometry","own","replicate","diffuse","photo_only"]
    with np.load(path) as a,np.load(previous) as full,np.load(reverse) as donor,np.load(reference) as ref:
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],full[k])
            np.testing.assert_array_equal(a[k],donor[k])
            np.testing.assert_array_equal(a[k],ref[k])
        labels = a["class_id"]
        count = np.bincount(full["photo_class"])[labels]
        z = {k:a[k].astype(float) for k in m["keys"]}
        for k,v in z.items():
            assert len(v)==m["queries"] and np.isfinite(v).all() and v.shape[1]==12
            summary(v[:,:9],m["results"][k])
            np.testing.assert_allclose(v[:,5].mean(),m["results"][k]["win"])
            assert v[:,9:].min()>=0 and v[:,9:].max()<=1
            # Columns 9-11 were computed in float64 before metric rounding.
            expected = (v[:,9]*99+(count-100)*v[:,10])/(count-1)
            assert abs(v[:,5]-expected).mean()<3e-5
            print(split,k,"AP/P/W/S/added/other",np.round(v[:,[0,1,5,9,10,11]].mean(0)*100,5),
                  "source/miss",m["results"][k]["source"],m["results"][k]["misses"])
        for k,t in (("own","locked_own"),("geometry","locked_base")):
            diff = abs(z[k][:,:2]-ref[t][:,:2])
            print(split,"replay",k,diff.mean(0),diff.max(0))
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
        s = {k:v[:,2] for k,v in z.items()}
        np.testing.assert_allclose(s["concentration"],1-donor["diversity"][:,0],atol=2e-6)
        np.testing.assert_allclose(s["w"],donor["word"][:,0],atol=2e-6)
        np.testing.assert_allclose(s["own"],s["w"]*s["geometry"],atol=2e-6)
        np.testing.assert_allclose(s["photo"],1-full["response"][:,1,3,0],atol=2e-6)
        np.testing.assert_allclose(s["relative"],s["concentration"]/(s["concentration"]+s["photo"]),atol=2e-6)
        np.testing.assert_allclose(s["replicate"],s["concentration"]*s["own"],atol=2e-6)
        np.testing.assert_allclose(s["diffuse"],s["own"]-s["replicate"],atol=2e-6)
        np.testing.assert_allclose(s["photo_only"],s["photo"]*s["own"],atol=2e-6)
        for k in ("w","concentration"):
            opposite = donor["word"][:,-1] if k=="w" else 1-donor["diversity"][:,-1]
            print(split,k,"reverse over forward",effect(opposite-z[k][:,11],labels))
        fwd = z["concentration"][:,11]
        rev = 1-donor["diversity"][:,-1]
        h1 = .5<fwd.mean()<rev.mean()
        groups = {}
        for group,n in (("all",count),("sources",np.full(len(labels),100)),("added",count-100)):
            rows = groups[group] = a["match_"+group].astype(float)
            assert rows.shape==(len(labels),4,8) and np.isfinite(rows).all()
            np.testing.assert_allclose(rows[:,:,0]/n[:,None],rows[:,:,1],atol=2e-7)
            assert rows[:,:,5:].min()>=0 and rows[:,:,5:].max()<=1 and rows[:,:,2].min()>=0
            np.testing.assert_allclose(rows[:,0,4]-rows[:,1,4],rows[:,2,4],atol=2e-6)
            keep = rows[:,0,0]>0
            print(split,group,"valid",keep.sum(),"coverage/span",rows[:,0,1].mean(),rows[keep,0,2].mean())
            for i,name in enumerate(m["match"]):
                x = rows[keep,i]
                print(group,name,"loggap x100",effect(x[:,4],labels[keep]),"raw gap x100",
                      effect(x[:,3],labels[keep]),"wins",np.round(x[:,5:].mean(0)*100,3))
        total = groups["all"]
        np.testing.assert_array_equal(total[:,0,0],groups["sources"][:,0,0]+groups["added"][:,0,0])
        np.testing.assert_allclose(total[:,:,3:]*total[:,:,0,None],sum(
            groups[k][:,:,3:]*groups[k][:,:,0,None] for k in ("sources","added")),atol=.0003)
        h2 = (total[:,[0,2],4].mean(0)>0).all()
        for k in ("own","diffuse","photo_only"):
            delta = z["replicate"]-z[k]
            print(split,"replicate vs",k,"AP",effect(delta[:,0],labels),"win",effect(delta[:,5],labels))
    return bool(h1),bool(h2),m["results"]


def decide(splits):
    h1,h2,rows = zip(*splits,strict=True)
    def avg(key):
        return np.mean([r[key]["ap_p"][0] for r in rows])
    h3 = avg("replicate")>max(avg(k) for k in ("own","diffuse","photo_only"))
    misses = sum(r["replicate"]["misses"]-r["own"]["misses"] for r in rows)
    print("replicate AP change",avg("replicate")-avg("own"),"extra misses",misses)
    print("H1 H2 H3",h1,h2,bool(h3 and misses<=0))


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
