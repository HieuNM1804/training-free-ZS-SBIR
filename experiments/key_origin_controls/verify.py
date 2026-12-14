"""Verify changes to norms and invariance of exact patch attention under key translation."""

import re

import numpy as np

from experiments.head_map_sharing.verify import DIR as OLD
from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/key-origin-controls/results"
PATHS = ("native","initial")
ROUTES = ("common","mean_axis","transverse","equal_norm","fixed_direction","negative_norm",
          "negative_centered","negative_shifted","cls_offset","cls_axis","non_cls")


def audit(s):
    f = DIR/f"origin-{s}.json"
    m,old = read(f),read(OLD/f"heads-{s}.json")
    assert m["branch"]=="research/key-origin-controls" and m["device"]=="Tesla T4" and m["seed"]==42
    assert m["heads"]==12 and m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(f.with_suffix(".npz"))
    keys = tuple(p+"_"+k for p in PATHS for k in ROUTES)
    assert tuple(m["conditions"])==keys and m["closure"]<1e-5
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(f.with_suffix(".npz")) as a,np.load(OLD/f"heads-{s}.npz") as b:
        q = a["class_id"]
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
        for p in PATHS:
            np.testing.assert_allclose(a[p+"_common"][:,:2],b["seen_"+p+"_common"][:,:2],atol=1e-4)
        for k,n in (("anchor",4096),("sketch",len(q)),("photo",m["photos"])):
            z = a[k].astype(float)
            assert z.shape==(n,2,11) and np.isfinite(z).all()
            assert (abs(z[:,:,[0,1,2,3,5,6,7]])<=1.00001).all()
            assert (z[:,:,9:]>=0).all() and np.max(z[:,:,9:])<1e-5
            np.testing.assert_allclose(z[:,:,0],b[k][:,:,8],atol=1e-6)
            print(s,k,"means",np.round(z.mean(0),5),"max error",np.max(z[:,:,9:],axis=(0,1)))
        for k in keys:
            y,r = a[k],m["results"][k]
            assert y.shape==(len(q),9) and np.isfinite(y).all()
            np.testing.assert_allclose(100*y[:,:2].mean(0,dtype=float),r["ap_p"])
            assert (y[:,1]==0).sum()==r["misses"] and (y[:,-2]<11).sum()==r["source"]
            print(s,k,np.round(r["ap_p"],4),r["source"],r["misses"],
                  effect(y[:,0]-a[k.split("_")[0]+"_common"][:,0],q))
        return a["anchor"]


if __name__=="__main__":
    np.testing.assert_allclose(*[audit(s) for s in SPLITS[:2]],atol=1e-5)
