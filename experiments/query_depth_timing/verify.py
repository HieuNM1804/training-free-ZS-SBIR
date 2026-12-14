"""Verify every recorded state and separate late CLS effects from earlier control changes."""

import re

import numpy as np

from experiments.last_query_specificity.verify import DIR as PREV
from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/query-depth-timing/results"


def audit(s):
    f = DIR/f"timing-{s}.json"
    m,old = read(f),read(PREV/f"specificity-{s}.json")
    assert m["branch"]=="research/query-depth-timing" and m["device"]=="Tesla T4"
    assert m["anchors"]==4096 and m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(f.with_suffix(".npz"))
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    times = ["input"]+[f"{op}{i:02}" for i in range(1,12) for op in ("attention","mlp")]
    assert times==m["times"]
    with np.load(f.with_suffix(".npz")) as a, np.load(PREV/f"specificity-{s}.npz") as b:
        ids,q = a["query_index"],a["class_id"]
        np.testing.assert_array_equal(ids,b["query_index"])
        for k in ("class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k][ids])
        assert len(ids)==m["pilot"] and (np.bincount(q)==32).all()
        for k,n in (("query_distance",len(q)),("photo_distance",m["photos"])):
            x = a[k]
            assert x.shape==(n,len(times)) and (x>=0).all() and np.isfinite(x).all()
            assert x[:,0].max()<1e-4
        for key,k in (("mlp11_individual","native"),("mlp11_mean","fixed"),("mlp10_individual","skip")):
            d = a[key][:,:2]-b[k][:,:2]
            print(s, key,"change in means vs earlier",100*d.mean(0,dtype=float),"max",abs(d).max(0))
            assert abs(d[:,0]).max()<5e-4 and abs(d[:,1]).max()<.00501
            assert abs(d.mean(0,dtype=float)).max()<1e-5
        # One AP differs per split under float32 with a smaller terminal photo batch.
        delta = a["input_individual"][:,:2]-a["input_mean"][:,:2]
        assert abs(delta).max()<5e-5 and np.count_nonzero(delta)<=1 and not delta[:,1].any()
        for time in times:
            result = []
            for tag in ("individual","mean"):
                k = time+"_"+tag
                x,r = a[k],m["results"][k]
                assert x.shape==(len(q),9) and np.isfinite(x).all()
                np.testing.assert_allclose(100*x[:,:2].mean(0,dtype=float),r["ap_p"])
                assert (x[:,1]==0).sum()==r["misses"] and (x[:,-2]<11).sum()==r["source"]
                result.append(x[:,0].astype(float))
            print(s,time,np.round(100*np.array(result).mean(1),4),"difference",effect(result[0]-result[1],q))
        for i in (10,11):
            start,mid,end = times[2*i-2:2*i+1]
            for left,right in ((mid,start),(end,mid),(end,start)):
                indiv = a[left+"_individual"][:,0].astype(float)-a[right+"_individual"][:,0]
                mean = a[left+"_mean"][:,0].astype(float)-a[right+"_mean"][:,0]
                print(s,left,"minus",right,"individual",effect(indiv,q),
                      "fixed",effect(mean,q),"interaction",effect(indiv-mean,q))
        for k in ("mlp11_individual","mlp11_mean","mlp10_individual"):
            print(s,"initial vs",k,effect(a["input_individual"][:,0]-a[k][:,0],q))
        return a["anchor_rms"]


if __name__=="__main__":
    np.testing.assert_allclose(*[audit(s) for s in SPLITS[:2]],atol=1e-5)
