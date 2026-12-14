"""Account for refreshed reference statistics separately from each side's readout change."""

import re

import numpy as np

from experiments.conditional_patch_response.verify import DIR as OLD
from experiments.last_query_geometry.verify import increments
from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/query-domain-intervention/results"


def verify(s):
    file = DIR/f"domain-{s}.json"
    m,ref = read(file),read(OLD/f"pilot-{s}.json")
    assert m["branch"]=="research/query-domain-intervention" and m["device"]=="Tesla T4"
    assert m["seed"]==42 and m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["order"]==["sketch","photo","reference"]
    assert m["npz_sha256"]==sha(file.with_suffix(".npz"))
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["b1_error"]<2e-6
    assert max(m["replay"],m["peak"])<1e-4
    for k,v in m["sources"].items():
        assert v==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    for k in ("classes","pilot","coverage","split","columns","bank"):
        assert m[k]==ref[k]
    with np.load(file.with_suffix(".npz")) as a, np.load(OLD/f"pilot-{s}.npz") as b:
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"]
        assert (np.bincount(q)==32).all() and len(q)==m["pilot"]
        for role,n in (("sketch",m["pilot"]),("photo",m["photos"])):
            val = a[role+"_cosine"]
            assert val.shape==(n,2) and np.isfinite(val).all() and (abs(val)<=1.00001).all()
            print(s, role, "cosine",np.round(val.mean(0,dtype=float),5))
        for name in ("visual","combined"):
            x = {}
            for idx in np.ndindex(2,2,2):
                tag = name+"_%d%d%d"%idx
                z = x[idx] = a[tag].astype(float)
                r = m["results"][tag]
                assert z.shape==(len(q),9) and np.isfinite(z).all()
                assert (z[:,-3]>=1).all() and (z[:,-3]<=z[:,-2]).all() and (z[:,-2]<=m["photos"]).all()
                np.testing.assert_allclose(100*z[:,:2].mean(0),r["ap_p"])
                assert r["misses"]==(z[:,1]==0).sum() and r["source"]==(z[:,-2]<11).sum()
                assert r["within"]==(z[:,-3]<11).sum()
                print(s,tag,np.round(r["ap_p"],4),r["source"],r["misses"])
            for tag,i in (("observed",0),("withheld",1)):
                d = x[i,i,i][:,:2]-b[name+"_"+tag][:,:2]
                print(tag,"pixel replay change vs earlier pilot",np.round(100*d.mean(0),6),"max",abs(d).max(0))
            for label,metric in (("AP",lambda z:z[:,0]),("source",lambda z:(z[:,-2]<11).astype(float))):
                values = {idx:metric(v) for idx,v in x.items()}
                y = increments(values)
                for i,side in enumerate(m["order"]):
                    print(s,name,label,side,effect(y[:,i],q))
                for j in (0,1):
                    interaction = (values[1,1,j]-values[0,1,j])-(values[1,0,j]-values[0,0,j])
                    print(s,name,label,"sketch x photo",j,effect(interaction,q))


def attenuation(s):
    file = DIR/f"attenuation-{s}.json"
    m,ref = read(file),read(OLD/f"pilot-{s}.json")
    assert m["seed"]==42 and m["device"]=="Tesla T4" and m["branch"]=="research/query-domain-intervention"
    assert m["order"]==["text","word","covariance"] and m["anchors"]==4096
    assert m["npz_sha256"]==sha(file.with_suffix(".npz")) and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert max(m[k] for k in ("b1_error","replay","original_error","error"))<1e-4
    for k,v in m["sources"].items():
        assert v==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    for k in ("queries","photos","classes","pilot","coverage","split","columns","bank"):
        assert m[k]==ref[k]
    with np.load(file.with_suffix(".npz")) as a, np.load(OLD/f"pilot-{s}.npz") as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"]
        diffs = {}
        for idx in np.ndindex(2,2,2):
            suffix = "_%d%d%d"%idx
            pair = []
            for name in ("observed","withheld"):
                tag = name + suffix
                z = a[tag]
                assert z.shape==(len(q),9) and np.isfinite(z).all()
                r = m["results"][tag]
                np.testing.assert_allclose(100*z[:,:2].mean(0,dtype=float),r["ap_p"])
                assert r["misses"]==(z[:,1]==0).sum() and r["source"]==(z[:,-2]<11).sum()
                assert r["within"]==(z[:,-3]<11).sum()
                if idx in ((0,0,0),(1,1,1)):
                    other=("combined_" if idx[0] else "visual_")+name
                    np.testing.assert_allclose(z[:,:2],b[other][:,:2],atol=1e-6,rtol=0)
                pair.append(z.astype(float))
            diffs[idx] = pair[1]-pair[0]
            print(s,suffix,np.round([100*x[:,0].mean() for x in pair],4),effect(diffs[idx][:,0],q))
        for j,metric in enumerate(("AP","P")):
            x = {idx:z[:,j] for idx,z in diffs.items()}
            parts = increments(x)
            for k,name in enumerate(m["order"]):
                print(s,metric,name,effect(parts[:,k],q))
            print(s,metric,"total attenuation",effect(parts.sum(1),q))


if __name__=="__main__":
    for s in SPLITS[:2]:
        verify(s)
        attenuation(s)
