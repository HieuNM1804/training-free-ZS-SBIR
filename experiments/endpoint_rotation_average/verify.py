"""Offline decomposition and independent links to axis, vote and spherical controls."""

import ast
import numpy as np

from experiments.conditional_spatial_axis.verify import DIR as AXIS, INDEX, ROOT, SPLITS, effect, read, sha, summary


DIR = ROOT/"docs/results/endpoint-rotation-average/results"


def metadata(split,integral=False):
    path = DIR/(("integral-" if integral else "rotation-")+split+".npz")
    prior = AXIS/f"origin-{split}.npz"
    m,old = [read(f.with_suffix(".json")) for f in (path,prior)]
    assert sha(path)==m["npz_sha256"] and sha(prior)==old["npz_sha256"]
    assert m["commit"]==("050624d58a85131a7fbcd053eebd442011329aea" if integral else
                         "2ff873e5b5da151135cc20e6abb305bc584eec1f")
    assert m["branch"]=="research/endpoint-rotation-average"
    for k in ("seed","device","anchors","coverage","bank","photos","classes","split","queries",
              "encoder_commit","tensors","capture_commit","matrix_sha256","matrix_replay","inquiry","models"):
        assert m[k]==old[k],k
    s = "experiments/endpoint_rotation_average/"
    files = [s+"study.py","tf_sbir/endpoint_rotation_average.py"]
    if integral:
        files += [s+"integral.py","tf_sbir/endpoint_joint_rotation.py"]
    assert m["sources"]=={**old["sources"],**{name:sha(ROOT/name) for name in files}}
    tree = ast.parse((ROOT/files[-2]).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="PLAN"]
    assert m["design"]==plan
    return m,path


def check(split):
    m,path = metadata(split)
    print(split,"error and overlap",m["maxerr"],m["overlap"])
    assert max(m["maxerr"])<3e-6 and m["overlap"]>0
    assert m["columns"]==["own","same_src","win_src","win","win_other"]
    assert m["keys"]==["word","invariant","residual","photo","photo_residual","assignment",
                       "assignment_residual","name_only","scrambled","raw_word"]
    assert m["controls"]==["own","axis","invariant","residual","negative","assignment_residual",
                           "photo_residual","scrambled","vote"]
    prior = [AXIS/f"origin-{split}.npz", AXIS/f"vote-pilot-{split}.npz",INDEX/f"parts-{split}.npz"]
    for f in prior:
        assert sha(f)==read(f.with_suffix(".json"))["npz_sha256"]
    with np.load(path) as a, np.load(prior[0]) as b, np.load(prior[1]) as vote, np.load(prior[2]) as g:
        ids,c = a["pilot"],a["class_id"]
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],g[k])
            np.testing.assert_array_equal(a[k][ids],vote[k])
        assert len(ids)==m["panel"]==len(np.unique(ids)) and np.all(np.bincount(c[ids])==32)
        x = {k:a[k].astype(float) for k in m["keys"]}
        for k,v in x.items():
            assert v.shape==(len(c),5) and np.isfinite(v).all()
            assert v[:,2:].min()>=0 and v[:,2:].max()<=1
            np.testing.assert_allclose(198*v[:,2],np.rint(198*v[:,2]),atol=2e-5,rtol=0)
            print(split,k,np.round(100*v.mean(0),4),"above chance",effect(v[:,2]-.5,c))
        for key,oldkey in (("invariant","spherical"),("assignment","dictionary")):
            d = abs(x[key]-b[oldkey])
            print("replay",key,d.mean(0),d.max(0))
            assert d.mean(0).max()<2e-5
        for key,src in (("residual","word"),("photo_residual","photo"),("assignment_residual","assignment")):
            np.testing.assert_allclose(1.5*x[key][:,:2],x[src][:,:2]-x["invariant"][:,:2],atol=2e-6)
        np.testing.assert_allclose(x["name_only"][:,:2]+x["photo_residual"][:,:2],
                                   x["residual"][:,:2],atol=2e-6)
        np.testing.assert_allclose(1.5*x["raw_word"][:,0]-.5*g["energy"][:,0],x["word"][:,0],atol=2e-6)
        y = {k:a["pilot_"+k].astype(float) for k in m["controls"]}
        for key,v in y.items():
            saved = m["results"][key]
            summary(v,saved)
            assert len(v)==len(ids) and np.isfinite(v).all()
            np.testing.assert_allclose(v[:,5].mean(),saved["win"])
            if key!="own":
                col = {"axis":"word","vote":"name_only","negative":"residual"}.get(key,key)
                factor = -1 if key=="negative" else 1
                np.testing.assert_allclose(v[:,2],y["own"][:,2]*(1+factor*x[col][ids,0]),atol=2e-6)
            print(split,"pilot",key,np.round([*saved["ap_p"],100*saved["win"]],5),saved["source"],saved["misses"])
        for key,old in (("own",vote["locked_own"]),("vote",vote["locked_vote"]),
                        ("axis",vote["locked_axis"]),("invariant",b["pilot_spherical"])):
            err = abs(y[key][:,:2]-old[:,:2])
            print("pilot replay",key,err.mean(0),err.max(0))
            assert err.mean(0).max()<2e-5 and err.max()<.010001
            np.testing.assert_array_equal(y[key][:,-2]<11,old[:,-2]<11)
        for key in ("own","axis","invariant","scrambled","negative"):
            d = y["residual"]-y[key]
            print(split,"residual vs",key,effect(d[:,0],c[ids]),effect(d[:,5],c[ids]))
        h1 = x["word"][:,0]-x["invariant"][:,0]
        h2 = x["residual"][:,2]-.5
        h3 = x["name_only"][:,2]-.5
        print(split,"word vs reference",effect(h1,c),"partial above chance",effect(h2,c),
              "vs scrambled",effect(h2+.5-x["scrambled"][:,2],c),
              "vote retention",h3.mean()/h2.mean())
        print(split,"source - alternative",*[effect(x[k][:,0]-x[k][:,1],c)
              for k in ("word","invariant","residual","photo_residual","name_only")])
        return (m["results"],(bool(h1.mean()>0),bool(h2.mean()>0 and h2.mean()+.5>x["scrambled"][:,2].mean()),
                              bool(h2.mean()>0 and h3.mean()>=.5*h2.mean())))


def decide(rows):
    r,h = zip(*rows,strict=True)
    def avg(k):
        return np.mean([m[k]["ap_p"][0] for m in r])
    v = "residual"
    gate = dict(above=all(m[v]["ap_p"][0]>75 for m in r),
                hits=sum(m[v]["source"]-m["own"]["source"] for m in r)>=0)
    for k in ("own","axis","invariant","scrambled"):
        gate["AP_"+k] = avg(v)>avg(k)
    for k in ("own","negative"):
        gate["win_"+k] = all(m[v]["win"]>m[k]["win"] for m in r)
    print("H1 H2 H3",h,"mean dAP",avg(v)-avg("own"))
    print("full gate",{k:bool(v) for k,v in gate.items()},"pass",all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
