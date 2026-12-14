"""Compare each query to visual direction, registration, and sign controls."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import DIR as PREVIOUS,effect

DIR=ROOT/"docs/results/patch-contrast-subspace/results"


def metadata(file,s):
    m=read(file)
    old=read(PREVIOUS/f"origins-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/patch-contrast-subspace"
    assert m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    for k,v in m["sources"].items():
        assert v==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    for key in ("classes","coverage","photos"):
        assert m[key]==old[key]
    assert m["npz_sha256"]==sha(file.with_suffix(".npz"))
    return m


def check(s):
    f=DIR/f"axis-{s}.json"
    m=metadata(f,s)
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["label_diagnostic"]
    assert np.max(m["errors"])<1e-4 and m["primary"]=="contrast"
    with np.load(f.with_suffix(".npz")) as a,np.load(PREVIOUS/f"origins-{s}.npz") as ref:
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],ref[k])
        q=a["class_id"]
        x=a[m["primary"]]
        flags=[]
        for tag,r in m["results"].items():
            z=a[tag]
            assert z.shape==(len(q),len(m["columns"])) and np.isfinite(z).all()
            assert (z[:,4]>=1).all() and (z[:,5]>=z[:,4]).all() and (z[:,5]<=m["photos"]).all()
            assert (z[:,5]<11).sum()==r["full"] and (z[:,4]<11).sum()==r["within"]
            assert (np.abs(z[:,:3])<=1.00001).all() and (z[:,8]>=0).all()
            avg=z.mean(0,dtype=float)
            np.testing.assert_allclose(avg,r["means"],atol=1e-8)
            np.testing.assert_allclose(r["common"]/avg[8],r["share"],atol=1e-8)
            assert 0<=r["share"]<=1
            print(s,tag,r["full"],r["within"],np.round([avg[1]-avg[2],avg[1]-avg[7],avg[6],r["share"]],5),
                  "top1",effect(x[:,6]-z[:,6],q),"hits",effect((x[:,5]<11).astype(float)-(z[:,5]<11),q))
            if tag in ("misregistered","wrong_feature"):
                flags.append((x[:,5]<11).sum()>r["full"] and x[:,6].mean()>avg[6])
        assert len(flags)==2
    return all(flags)


def center(s):
    f=DIR/f"center-{s}.json"
    m=metadata(f,s)
    before=DIR/f"axis-{s}.json"
    assert m["reference"]==sha(before)
    assert m["anchors"]==4096 and m["bank"]==read(PREVIOUS/f"direction-{s}.json")["bank"]
    assert m["replay"]<1e-5 and m["label_diagnostic"] and m["primary"]=="seen"
    with np.load(f.with_suffix(".npz")) as a,np.load(before.with_suffix(".npz")) as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q=a["class_id"]
        x=a["seen"]
        np.testing.assert_array_equal(a["base"][:,4:6]<11,b["contrast"][:,4:6]<11)
        np.testing.assert_allclose(a["seen_bias"],(a["odd_bias"]+a["even_bias"])/2,atol=1e-6)
        np.testing.assert_allclose(a["seen"][:,:3],(a["odd"][:,:3]+a["even"][:,:3])/2,atol=1e-6)
        flags=[]
        for tag,r in m["results"].items():
            z=a[tag]
            c=a[tag+"_bias"]
            assert len(c)==m["photos"] and abs(c.mean())<1e-8
            assert z.shape==(len(q),9) and np.isfinite(z).all()
            np.testing.assert_allclose(z.mean(0,dtype=float),r["means"],atol=1e-8)
            np.testing.assert_allclose(np.mean(c*c)/r["means"][8],r["shared"],atol=1e-9)
            np.testing.assert_allclose(1-np.mean(c*c)/np.mean(a["base_bias"]**2),r["explained"],atol=1e-9)
            assert r["full"]==(z[:,5]<11).sum() and r["within"]==(z[:,4]<11).sum()
            if tag not in ("center_direction","wrong_read","pc1_both"):
                # The candidate-specific subtraction cancels across queries
                # after one overall mean is restored.
                src=a["source_id"]
                difference=(a["base"][:,0]-z[:,0])-(a["base_bias"]-c)[src]
                np.testing.assert_allclose(difference,difference.mean(),atol=1e-6,rtol=0)
            print(s,tag,"common",round(r["shared"],5),"explained",round(r["explained"],5),r["full"],
                  "top1",effect(x[:,6]-z[:,6],q),"hits",effect((x[:,5]<11).astype(float)-(z[:,5]<11),q))
            if tag in ("base","wrong_read","isotropic"):
                flags.append((x[:,5]<11).sum()>r["full"] and x[:,6].mean()>r["means"][6])
        assert len(flags)==3
    return all(flags)


if __name__=="__main__":
    conditions=[check(s) for s in SPLITS[:2]]
    print("Advance",all(conditions))
    centered=[center(s) for s in SPLITS[:2]]
    print("Advance after seen centering",all(centered))
