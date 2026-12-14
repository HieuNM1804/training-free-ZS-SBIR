"""Check query-space distances and the pilot against the independently factored attention endpoints."""

import re

import numpy as np

from experiments.last_query_geometry.verify import DIR as OLD
from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/last-query-specificity/results"
KEYS = ("native","query","shift","individual","opposite","fixed","fixed_off","skip","uniform")


def check(s):
    path = DIR/f"specificity-{s}.json"
    m,ref = read(path),read(OLD/f"geometry-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/last-query-specificity"
    assert m["anchors"]==4096 and m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(path.with_suffix(".npz"))
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==ref[k]
    for k,h in m["sources"].items():
        assert h==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path.with_suffix(".npz")) as a, np.load(OLD/f"geometry-{s}.npz") as b:
        for k in ("query_index","class_id","source_id","gallery_class"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"][a["query_index"]]
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for role,n in (("anchors",4096),("sketch",m["queries"]),("photo",m["photos"])):
            z = a[role].astype(float)
            assert z.shape==(n,10) and np.isfinite(z).all()
            np.testing.assert_allclose(z[:,5],z[:,4]+2*z[:,2]-z[:,3],rtol=2e-5,atol=2e-4)
            np.testing.assert_allclose(z[:,1]**2,z[:,0]**2+z[:,4]+2*z[:,9]*z[:,0],rtol=2e-5)
            np.testing.assert_allclose(z[:,3],m["center_shift"]**2,rtol=1e-5)
            assert (np.abs(z[:,6:9])<=1.00001).all() and (z[:,8]>=0).all()
            if role=="anchors":
                np.testing.assert_allclose(z[:,2].mean(),z[:,3].mean(),rtol=1e-5,atol=1e-6)
            scale = np.mean(z[:,1]**2)/np.mean(z[:,0]**2)
            print(s,role,"mean stats",np.round(z.mean(0),5),"distance ratio",round(scale,6),
                  "off closer",round((z[:,1]<z[:,0]).mean(),5),"relative residual",round(z[:,4].mean()/z[:,5].mean(),5))
        for k in KEYS:
            vals = a[k]
            r = m["results"][k]
            assert vals.shape==(len(q),9) and np.isfinite(vals).all()
            np.testing.assert_allclose(100*vals[:,:2].mean(0,dtype=float),r["ap_p"])
            assert r["misses"]==(vals[:,1]==0).sum() and r["source"]==(vals[:,-2]<11).sum()
            print(s,k,np.round(r["ap_p"],4),r["source"],r["misses"],
                  "AP versus native",effect(vals[:,0]-a["native"][:,0],q))
        for k,l in (("native","m0_s0_r0"),("query","m1_s1_r1")):
            print(k,"mean change vs independently factored endpoint in pp",
                  100*(a[k][:,:2]-b[l][:,:2]).mean(0,dtype=float))
        for k,l in (("query","shift"),("query","individual"),("query","fixed_off"),("fixed_off","fixed"),
                    ("query","skip"),("fixed","uniform")):
            print(s,k,"minus",l,effect(a[k][:,0]-a[l][:,0],q))
        joint = a["query"][:,0]-a["shift"][:,0]-a["individual"][:,0]+a["native"][:,0]
        print(s,"interaction",effect(joint,q))
        return a["anchors"]


if __name__=="__main__":
    np.testing.assert_allclose(*[check(s) for s in SPLITS[:2]],rtol=1e-5,atol=1e-5)
