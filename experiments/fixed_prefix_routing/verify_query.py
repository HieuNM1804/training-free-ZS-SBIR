"""Matched self-edge and query substitutions, conditioning on the same anchors."""

import numpy as np

from experiments.fixed_prefix_routing.verify import DIR, ROOT, read, sha, plan
from experiments.fixed_prefix_routing.verify_replay import LOCK as PREVIOUS, SPLITS, effect


LOCK = DIR/"read-lock.json"
COMMIT = "a1c87806817cc4484a638f57771d49d3b9844a77"
KEYS = ("native","conditional","initial","static")


def check(s):
    f = DIR/f"read-{s}.npz"
    prior = DIR/f"explicit-{s}.npz"
    m,r = [read(p.with_suffix(".json")) for p in (f,prior)]
    assert m["commit"]==COMMIT and m["plan"]==plan("query.py")
    assert m["reference"]==sha(prior.with_suffix(".json"))
    assert m["keys"]==list(KEYS)
    assert m["npz_sha256"]==sha(f) and r["npz_sha256"]==sha(prior)
    for k in ("queries","photos","text","split","classes","seed","coverage","device","branch","anchors","bank"):
        assert m[k]==r[k]
    assert m["errors"]["folded"]<1e-4 and m["errors"]["static"]<1e-5
    files = ["experiments/fixed_prefix_routing/query.py","experiments/fixed_prefix_routing/compare.py",
             "tf_sbir/static_patch_read.py","tf_sbir/single_noun.py"]
    assert m["sources"]=={**r["sources"],**{k:sha(ROOT/k) for k in files}}
    if s=="tuberlin":
        cfg = read(LOCK)
        assert m["lock"]==sha(LOCK) and cfg["prior"]==sha(PREVIOUS)
        assert cfg["reports"]=={f"read-{t}.json":sha(DIR/f"read-{t}.json") for t in SPLITS[:2]}
        for k in ("plan","sources","commit"):
            assert m[k]==cfg[k]
    else:
        assert m["lock"] is None
    with np.load(f) as a,np.load(prior) as previous:
        labels = a["class_id"]
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],previous[k])
        matched = np.abs(a["full_static"][:,:2]-previous["explicit_conditional"][:,:2])
        print(s,"replay",matched.mean(0),matched.max(0))
        assert matched.max()<1e-6
        if s!="tuberlin":
            np.testing.assert_array_equal(a["source_id"],previous["source_id"])
            p = ROOT/f"docs/results/static-patch-read/results/full-{s}.npz"
            assert sha(p)==read(p.with_suffix(".json"))["npz_sha256"]
            with np.load(p) as legacy:
                for k in ("class_id","source_id","query_index"):
                    np.testing.assert_array_equal(a[k],legacy[k])
                for k in KEYS:
                    diff = abs(a["visual_"+k][:,:2]-legacy["visual_"+k][:,:2])
                    print(s,k,"visual replay",diff.mean(0),diff.max(0))
                    assert diff.mean(0).max()<2e-5 and diff.max()<.010001
                x = legacy["combined_static"][:,0].astype(float)-legacy["combined_conditional"][:,0]
                print(s,"old fixed query",effect(x,labels))
        results = []
        for arm in ("visual","full"):
            v = []
            for name in KEYS:
                k = arm+"_"+name
                x = a[k].astype(float)
                row = m["results"][k]
                assert x.shape[0]==m["queries"] and np.isfinite(x).all()
                np.testing.assert_allclose(100*x[:,:2].mean(0),row["ap_p"])
                assert (x[:,1]==0).sum()==row["misses"]
                if s!="tuberlin":
                    assert (x[:,7]<11).sum()==row["source"]
                    np.testing.assert_allclose(x[:,5].mean(),row["win"])
                print(s,k,np.round(row["ap_p"],6),row["misses"],row.get("source",""))
                v.append(x)
            native,conditional,initial,fixed = v
            query = .5*(fixed-conditional+initial-native)
            edge = .5*(fixed-initial+conditional-native)
            np.testing.assert_allclose(query+edge,fixed-native,atol=1e-10)
            for name,d in (("replace_q",fixed-conditional),("edge",conditional-native),("replace_q_initial",initial-native),
                           ("averaged_q",query),("averaged_edge",edge),("joint",fixed-native)):
                print(s,arm,name,"AP",effect(d[:,0],labels))
            if s!="tuberlin":
                print(s,arm,"win",effect(fixed[:,5]-conditional[:,5],labels))
            results.append(np.stack([fixed[:,0]-conditional[:,0],query[:,0],edge[:,0],fixed[:,0]-native[:,0]],axis=1))
        return np.asarray(m["classes"])[labels],np.stack(results,axis=1)


def combine(rows):
    names = [np.array(["tu/"+v for v in x]) if i==2 else x for i,(x,_) in enumerate(rows)]
    ids = np.unique(np.concatenate(names))
    n = len(ids)
    assert n==72
    samples = np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=5000)
    w = np.vstack((np.ones((1,n)),samples))
    estimates = []
    for k,(_,v) in zip(names,rows,strict=True):
        j = np.searchsorted(ids,k)
        count = np.bincount(j,minlength=n)
        total = np.zeros((n,8))
        np.add.at(total,j,v.reshape(len(j),-1))
        assert (w@count).min()>0
        estimates.append(((w@total)/(w@count)[:,None]).reshape(len(w),2,4))
    x = 100*np.mean(estimates,axis=0)
    for name,vals in (("visual",x[:,0]),("full",x[:,1]),("attenuation",x[:,0]-x[:,1])):
        print("average",name,np.round(np.vstack([vals[:1],np.quantile(vals[1:],[.025,.975],axis=0)]),6))


if __name__=="__main__":
    combine([check(s) for s in SPLITS])
