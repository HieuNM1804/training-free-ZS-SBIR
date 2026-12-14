"""Check the localized KL intervention and distinguish metric rounding from rank effects."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


DIR=ROOT/"docs/results/location-change-evidence/results"
BASE=ROOT/"docs/results/patch-input-domain/results"


def metadata(s,prefix):
    path=DIR/f"{prefix}-{s}.json"
    info=read(path)
    old=read(BASE/f"pilot-{s}.json")
    assert info["branch"]=="research/location-change-evidence" and info["device"]=="Tesla T4"
    assert info["seed"]==42 and re.fullmatch("[0-9a-f]{40}",info["commit"])
    for k,v in info["sources"].items():
        assert v==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    for k in ("classes","coverage","photos","queries","bank"):
        assert info[k]==old[k]
    assert info["photos"]==PROTOCOL[s][1] and sha(path.with_suffix(".npz"))==info["npz_sha256"]
    if prefix=="precision":
        assert info["label_diagnostic"] and info["reference"]==sha(DIR/f"pilot-{s}.json")
    else:
        assert info["primary"]=="spatial" and info["b1_error"]<2e-6 and max(info["errors"])<1e-4
    return info


def interval(x,q):
    r=paired(x.astype(float),q)
    return np.round([r["mean"],*r["class_ci"]],5)


def audit(s):
    info=metadata(s,"pilot")
    check=metadata(s,"precision")
    with np.load(DIR/f"pilot-{s}.npz") as a,np.load(DIR/f"precision-{s}.npz") as b,np.load(
            BASE/f"pilot-{s}.npz") as old:
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],old[k])
        np.testing.assert_array_equal(a["source_id"],old["source_id"])
        q=a["class_id"]
        assert (np.bincount(q)==32).all()
        assert a["cost"].shape==(len(q),3,2) and (a["cost"][:,:,0]<=a["cost"][:,:,1]+1e-5).all()
        print(s,"cost",a["cost"].mean(0),interval(a["cost"][:,1,0]-a["cost"][:,2,0],q))
        for tag,entry in info["results"].items():
            x=a[tag]
            assert np.isfinite(x).all() and x.shape==(len(q),9)
            assert ((x[:,:2]>=0)&(x[:,:2]<=1)).all()
            np.testing.assert_allclose(x[:,:2].mean(0,dtype=float)*100,entry["metrics"],atol=1e-8)
            misses=x[:,1]==0
            base=a["base"][:,1]==0
            assert misses.sum()==entry["misses"] and (x[:,-2]<11).sum()==entry["full"]
            print(tag,interval(100*(x[:,0]-a["base"][:,0]),q),"introduced",int((misses&~base).sum()),
                  "recovered",int((base&~misses).sum()))
        for k,r in check["results"].items():
            x=b[k]
            np.testing.assert_allclose(x.mean(0),r["means"],atol=1e-9)
            np.testing.assert_allclose(x[:,:2],a[k][:,:2],atol=1e-5,rtol=0)
            assert r["replay"]<1e-5
            np.testing.assert_array_equal([int((x[:,j]==0).sum()) for j in (1,3)],r["missed"])
            print(k,"direct minus official AP",100*(x[:,2]-x[:,0]).mean())
    return {k:v["metrics"][0] for k,v in info["results"].items()}


if __name__=="__main__":
    rows=[audit(s) for s in SPLITS[:2]]
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print(means)
    print("Advance",all(means["spatial"]>means[k] for k in ("base","scramble","wrong_word")))
