"""Reconstruct the decision, compare directly with the previous lock and verify the pixel API."""

import re

import numpy as np

from experiments.early_write_ablation.verify import (DIR as PREV,CANONICAL,ROOT,SPLITS,PROTOCOL,
                                                   effect,read,sha)

DIR = ROOT/"docs/results/static-patch-read/results"
LOCK = DIR/"transfer-lock.json"
DIGEST = "0b47de2992319daf46fe26832e01baf1271f91346fa8418d39b66afd796aeea5"
KEYS = ("native","conditional","initial","static")


def check_file(name,s):
    path = DIR/f"{name}-{s}.json"
    m,old = read(path),read(PREV/path.name)
    assert m["device"]=="Tesla T4" and m["branch"]=="research/static-patch-read" and m["seed"]==42
    assert m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(path.with_suffix(".npz"))
    assert old["npz_sha256"]==sha(PREV/path.with_suffix(".npz").name)
    for k in ("split","classes","coverage","bank"):
        assert m[k]==old[k]
    for k,v in m["sources"].items():
        assert v==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    return path,m,old


def summary(x,r,diag=True):
    assert x.shape[1]==(9 if diag else 2) and np.isfinite(x).all()
    assert (x[:,:2]>=0).all() and (x[:,:2]<=1.000001).all()
    np.testing.assert_allclose(100*x[:,:2].mean(0,dtype=float),r["ap_p"])
    assert r["misses"]==(x[:,1]==0).sum()
    if diag:
        assert r["source"]==(x[:,-2]<11).sum() and r["within"]==(x[:,-3]<11).sum()
        assert (x[:,-3]>=1).all() and (x[:,-3]<=x[:,-2]).all()


def contrast(x,q):
    a,b,c,d = [x[k] for k in KEYS]
    fixed = ((c-a)+(d-b))/2
    gate = ((b-a)+(d-c))/2
    np.testing.assert_allclose(fixed+gate,d-a,atol=1e-12)
    print("query",effect(fixed,q),"gate",effect(gate,q),"both",effect(d-a,q))


def check(s,lock):
    p,m,old = check_file("full",s)
    assert m["plan"]==lock["plan"] and m["columns"]==old["columns"]
    assert m["b1_error"]<2e-6 and m["replay"]<1e-4 and m["error"]<1e-5
    assert lock["reports"][s]==sha(p) and lock["earlier"][s]==sha(PREV/p.name)
    with np.load(p.with_suffix(".npz")) as a,np.load(PREV/p.with_suffix(".npz").name) as b:
        for k in ("query_index","source_id","class_id","pilot"):
            np.testing.assert_array_equal(a[k],b[k])
        q,pilot = a["class_id"],a["pilot"]
        assert len(q)==m["queries"] and (np.bincount(q[pilot])==32).all()
        np.testing.assert_array_equal(a["query_index"],np.arange(len(q)))
        for role in ("visual_","combined_"):
            delta = a[role+"native"][:,:2]-b[role+"observed"][:,:2]
            assert abs(delta[:,0]).max()<.002 and abs(delta[:,1]).max()<.00501
            assert np.abs(delta).mean(0,dtype=float).max()<1e-6
        for phase,idx in (("pilot",pilot),("complement",~pilot),("full",np.ones(len(q),bool))):
            for role in ("visual_","combined_"):
                x = {}
                for key in KEYS:
                    z = a[role+key][idx]
                    r = m["results"][role+key][phase]
                    summary(z,r)
                    x[key] = z[:,0].astype(float)
                    if phase=="full":
                        print(s,role+key,np.round(r["ap_p"],5),r["misses"],r["source"])
                if phase!="pilot":
                    print(s,phase,role,"vs withheld",effect(x["static"]-b[role+"withheld"][idx,0],q[idx]))
                    contrast(x,q[idx])
        assert m["results"]["visual_static"]["complement"]["ap_p"][0]>old["results"]["visual_withheld"]["complement"]["ap_p"][0]
        new,ref = m["results"]["combined_static"]["full"],old["results"]["combined_withheld"]["full"]
        assert new["ap_p"][0]>max(75.,ref["ap_p"][0])
        return (new["source"]-ref["source"])/len(q)


def replay(s,lock):
    p,m,old = check_file("replay",s)
    transfer = s==SPLITS[-1]
    assert m["lock"]==(DIGEST if transfer else None)
    assert m["commit"]==lock["commit"] and m["sources"]==lock["sources"] and max(m["errors"].values())<5e-4
    with np.load(p.with_suffix(".npz")) as a,np.load(PREV/p.with_suffix(".npz").name) as b:
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"]
        assert len(q)==m["queries"]
        for key in ("combined_original","combined_static"):
            assert len(a[key])==len(q)
            summary(a[key],m["results"][key],not transfer)
        np.testing.assert_allclose(a["combined_original"][:,:2],b["combined_original"][:,:2],atol=1e-6)
        x = a["combined_static"]
        if not transfer:
            with np.load(DIR/f"full-{s}.npz") as c:
                np.testing.assert_array_equal(a["source_id"],c["source_id"])
                y = c["combined_static"]
                d = abs(x[:,:2]-y[:,:2])
                np.testing.assert_array_equal(x[:,-2]<11,y[:,-2]<11)
                assert d.mean(0,dtype=float).max()<2e-6 and d[:,0].max()<.01 and d[:,1].max()<.00501
                print("replay",s,"max",d.max(0),"mean absolute",d.mean(0,dtype=float))
        print("canonical",s,m["results"]["combined_static"],
              "vs prior lock",effect(x[:,0]-b["combined_withheld"][:,0],q))


if __name__=="__main__":
    assert sha(LOCK)==DIGEST
    record = read(LOCK)
    assert record["method"]=="combined_static" and record["config"]=="601/10/601/30"
    assert record["anchors"]==4096 and record["seed"]==42
    assert np.mean([check(s,record) for s in SPLITS[:2]])>=0
    for split in SPLITS:
        replay(split,record)
