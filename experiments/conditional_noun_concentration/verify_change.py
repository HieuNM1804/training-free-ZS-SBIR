"""Verify signed concentration at matched combined score and on the official output."""

import ast
import numpy as np

from experiments.conditional_noun_concentration.verify import DIR, ROOT, SPLITS, read, sha, effect, summary


def check(s):
    p,old,pilot = (DIR/f"{tag}-{s}.npz" for tag in ("change","collision","retained-pilot"))
    m,o,b = [read(v.with_suffix(".json")) for v in (p,old,pilot)]
    for f,meta in ((p,m),(old,o),(pilot,b)):
        assert sha(f)==meta["npz_sha256"]
    assert m["commit"]=="9642df3da3d574f020648ca6a7c68827e8c1534a"
    for key in ("seed","split","tensors","branch","device","encoder_commit","photos","queries","coverage",
                "classes","bank","anchors"):
        assert m[key]==o[key]==b[key]
    assert m["groups"]==["all","head","tail"] and m["panel"]==b["panel"] and m["columns"]==b["columns"]
    assert m["keys"]==["own","release","concentrate","no_shift","no_collision","photo_average",
                       "raw","peeled","relative","geometry"]
    assert m["fields"]==["bracketed","positives","width","delta","photo","joint","lower","upper",
                         "bracket_win","flips_plus","flips_minus"]
    script = "experiments/conditional_noun_concentration/change.py"
    module = "tf_sbir/prior_collision_change.py"
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign)
             and isinstance(v.targets[0],ast.Name) and v.targets[0].id=="PLAN"]
    assert plan==m["design"] and max(m["errors"])<1e-9
    assert m["sources"]=={**o["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    with np.load(p) as a,np.load(old) as z,np.load(pilot) as ref:
        ids,c = a["query_index"],a["class_id"]
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],ref[k])
            np.testing.assert_array_equal(a[k],z[k][ids])
        v = {k:a[k].astype(float) for k in m["keys"]}
        for k,x in v.items():
            saved = m["results"][k]
            summary(x,saved)
            np.testing.assert_allclose(x[:,5].mean(),saved["win"])
            print(s,k,"AP P win",np.round([*saved["ap_p"],100*saved["win"]],6),saved["source"],saved["misses"])
        for k,tag in (("own","own"),("raw","replicate"),("no_shift","diffuse"),
                      ("photo_average","photo_only"),("relative","relative"),("geometry","geometry")):
            diff = abs(v[k][:,:2]-z[tag][ids,:2])
            print(s,"replay",k,diff.mean(0),diff.max(0))
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
        fields = {k:x[:,2] for k,x in v.items()}
        base = fields["own"]
        np.testing.assert_allclose(fields["peeled"],z["concentration"][ids,2]-z["photo"][ids,2],atol=2e-6)
        np.testing.assert_allclose(fields["release"],base*(1-fields["peeled"]),atol=2e-6)
        np.testing.assert_allclose(fields["concentrate"],base*(1+fields["peeled"]),atol=2e-6)
        np.testing.assert_allclose(fields["release"],fields["no_shift"]+fields["photo_average"],atol=2e-6)
        bracket = a["brackets"].astype(float)
        assert bracket.shape==(len(ids),3,11) and np.isfinite(bracket).all()
        np.testing.assert_array_equal(bracket[:,0,:2],bracket[:,1:,:2].sum(1))
        np.testing.assert_allclose(bracket[:,:,3],bracket[:,:,4]-bracket[:,:,5],atol=2e-7)
        assert (bracket[:,:,0]<=bracket[:,:,1]).all()
        assert (bracket[:,1,1]<=(100 if s=="sketchy_1" else 200)).all()
        weighted = bracket[:,:,2:]*bracket[:,:,:1]
        np.testing.assert_allclose(weighted[:,0],weighted[:,1:].sum(1),atol=2e-4,rtol=1e-5)
        for i,k in enumerate(m["groups"]):
            r = bracket[:,i]
            valid = r[:,0]>0
            x,labels = r[valid],c[valid]
            print(s,k,"valid",valid.sum(),"obs",int(x[:,0].sum()),"of",int(r[:,1].sum()),
                  "width",x[:,2].mean(),"gaps",effect(x[:,3],labels),"win",np.round(100*x[:,6:9].mean(0),3),
                  "two neighbour net",np.round(x[:,9:].mean(0),5),"plus - minus",effect(x[:,9]-x[:,10],labels))
            if k=="head":
                h1 = x[:,3].mean()>0
                h2 = x[:,9].mean()>x[:,10].mean() and (v["release"][:,0]-v["concentrate"][:,0]).mean()>0
        for k in ("own","concentrate","no_shift","no_collision"):
            delta = v["release"]-v[k]
            print(s,"release vs",k,"AP",effect(delta[:,0],c),"win",effect(delta[:,5],c))
        return bool(h1),bool(h2),m["results"]


def decide(splits):
    h1,h2,rows = zip(*splits,strict=True)
    def avg(k):
        return np.mean([m[k]["ap_p"][0] for m in rows])
    primary = "release"
    misses = sum(r[primary]["misses"]-r["own"]["misses"] for r in rows)
    gate = dict(above=all(m[primary]["ap_p"][0]>75 for m in rows),misses=misses<=0,
                win=sum(m[primary]["win"]-m["own"]["win"] for m in rows)>=0)
    for k in ("own","concentrate","no_shift","no_collision"):
        gate[k] = avg(primary)>avg(k)
    print("H1 H2",h1,h2,"dAP",avg(primary)-avg("own"),"extra misses",misses)
    print("full gate",{k:bool(v) for k,v in gate.items()},"pass",all(gate.values()))


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
