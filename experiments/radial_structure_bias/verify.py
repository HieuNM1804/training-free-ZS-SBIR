"""Verify the geometry split, class-wise uncertainty and the decision on category trials."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import DIR as OLD,effect

DIR=ROOT/"docs/results/radial-structure-bias/results"


def info(path,s):
    meta=read(path)
    assert meta["branch"]=="research/radial-structure-bias" and meta["device"]=="Tesla T4"
    assert re.fullmatch("[0-9a-f]{40}",meta["commit"]) and meta["seed"]==42
    old=read(OLD/f"origins-{s}.json")
    for key,v in meta["sources"].items():
        assert v==(old["sources"][key] if key=="checkpoint" else sha(ROOT/key)),key
    for k in ("coverage","classes","photos"):
        assert meta[k]==old[k]
    assert meta["npz_sha256"]==sha(path.with_suffix(".npz"))
    return meta


def audit(s):
    path=DIR/f"radial-{s}.json"
    m=info(path,s)
    f=DIR/f"pilot-{s}.json"
    p=info(f,s)
    assert m["label_diagnostic"] and (m["queries"],m["photos"])==PROTOCOL[s]
    assert p["reference"]==sha(path) and p["bank"]==read(OLD/f"direction-{s}.json")["bank"]
    assert p["b1_error"]<2e-6 and p["replay"]<1e-4
    with np.load(path.with_suffix(".npz")) as a,np.load(f.with_suffix(".npz")) as b,np.load(
            OLD/f"profile-{s}.npz") as old:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],old[k])
            np.testing.assert_array_equal(b[k],a[k][b["query_index"]])
        q=a["class_id"]
        np.testing.assert_array_equal(np.bincount(b["class_id"]),np.full(len(m["classes"]),32))
        np.testing.assert_array_equal(a["direct"][:,4:6]<11,old["drawing8_layer00_ranks"]<11)
        for k,r in m["results"].items():
            z=a[k]
            e=a[k+"_energy"]
            common=a[k+"_pref"]
            assert len(common)==m["photos"] and len(z)==len(e)==len(q)
            np.testing.assert_allclose(z.mean(0,dtype=float),r["means"],atol=1e-8)
            np.testing.assert_allclose(e.mean(0),r["total"],atol=1e-9)
            np.testing.assert_allclose(np.mean(common**2),e[:,1].mean(),atol=1e-9)
            np.testing.assert_allclose(r["shared"],e[:,1].sum()/e[:,0].sum(),atol=1e-9)
            assert (z[:,5]<11).sum()==r["full"] and (z[:,4]<11).sum()==r["within"]
            hit=(a["residual"][:,5]<11).astype(float)-(z[:,5]<11)
            print(s,k,"share",round(100*r["shared"],3),"hits",r["full"],"residual minus arm",effect(hit,q))
        for n in ("","null_"):
            np.testing.assert_allclose(a["direct"][:,:3],a[n+"rings"][:,:3]+a[n+"residual"][:,:3],atol=1e-5)
            np.testing.assert_allclose(a["direct_pref"],a[n+"rings_pref"]+a[n+"residual_pref"],atol=1e-7)
        assert all(m["results"]["residual"]["full"]>m["results"][x]["full"] and
                   m["results"]["residual"]["shared"]<m["results"][x]["shared"] for x in ("direct","null_residual"))
        for k,r in p["results"].items():
            x=b[k]
            assert ((x[:,:2]>=0)&(x[:,:2]<=1)).all() and len(x)==p["queries"]
            np.testing.assert_allclose(x[:,:2].mean(0,dtype=float)*100,r["metrics"],atol=1e-8)
            assert (x[:,7]<11).sum()==r["full"] and (x[:,6]<11).sum()==r["within"]
            print(k,np.round(r["metrics"],4),effect(x[:,0]-b["base"][:,0],b["class_id"]))
    return {k:v["metrics"][0] for k,v in p["results"].items()}


if __name__=="__main__":
    rows=[audit(s) for s in SPLITS[:2]]
    mean={k:float(np.mean([v[k] for v in rows])) for k in rows[0]}
    print("Average",mean)
    print("Advance",all(mean["residual"]>mean[v] for v in ("base","direct","null_residual","equal_strength")))
