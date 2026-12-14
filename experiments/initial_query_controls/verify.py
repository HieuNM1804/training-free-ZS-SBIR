"""Check the three learned constants and attribution on original and standardized descriptors."""

import re

import numpy as np

from experiments.last_query_geometry.verify import increments
from experiments.last_query_specificity.verify import DIR as PREV
from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/initial-query-controls/results"
CUBE = ("zero","token","offset","offset_token","bias","bias_token","affine","initial")
REST = ("native","withheld","opposite","permuted","permuted_scale","reassigned","mass_only","location_only")


def verify(path,s,name,keys):
    m,old = read(path),read(PREV/f"specificity-{s}.json")
    assert m["branch"]=="research/"+name and m["device"]=="Tesla T4" and m["seed"]==42
    assert m["heads"]==12 and m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(path.with_suffix(".npz"))
    assert tuple(m["conditions"])==keys and m["closure"]<1e-5
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path.with_suffix(".npz")) as data:
        a = {k:data[k] for k in data.files}
    ids,q = a["query_index"],a["class_id"]
    with np.load(PREV/f"specificity-{s}.npz") as b:
        np.testing.assert_array_equal(ids,b["query_index"])
        for k in ("class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k][ids])
    assert len(ids)==m["pilot"] and (np.bincount(q)==32).all()
    for k in keys:
        cols=[]
        for p in ("raw_","seen_"):
            y,r = a[p+k],m["results"][p+k]
            assert y.shape==(len(q),9) and np.isfinite(y).all()
            np.testing.assert_allclose(100*y[:,:2].mean(0,dtype=float),r["ap_p"])
            assert (y[:,1]==0).sum()==r["misses"] and (y[:,-2]<11).sum()==r["source"]
            cols.append(np.round(r["ap_p"],4).tolist()+[r["source"],r["misses"]])
        print(s,k,*cols)
    return a,m


def audit(s):
    a,m = verify(DIR/f"constant-{s}.json",s,"initial-query-controls",CUBE+REST)
    q = a["class_id"]
    with np.load(PREV/f"specificity-{s}.npz") as b:
        for k,l in (("zero","uniform"),("native","native"),("withheld","query")):
            np.testing.assert_allclose(a["seen_"+k][:,:2],b[l][:,:2],atol=1e-4)
    for label in ("anchor","sketch","photo"):
        x = a[label]
        assert x.shape==(12,12,6) and np.isfinite(x).all()
        np.testing.assert_allclose(x[7,:,3],1,atol=1e-6)
        np.testing.assert_allclose(x[10,:,3],-1,atol=1e-6)
        np.testing.assert_allclose(x[7,:,1],x[10,:,1])
        np.testing.assert_allclose(x[0,:,0],49/50,atol=1e-6)
        np.testing.assert_allclose(x[0,:,2],np.log(49),atol=1e-6)
        print(label,"token, bias, initial, native, withheld",np.round(x.mean(1)[[1,4,7,8,9]],4))
    gram = a["gram"].astype(float)
    assert gram.shape==(12,3,3) and np.linalg.eigvalsh(gram).min()>-1e-5
    full = gram.sum(0)
    print("bias vs token cosine",full[0,2]/np.sqrt(full[0,0]*full[2,2]))
    for p in ("raw_","seen_"):
        effects = increments({ix:a[p+k][:,0].astype(float) for ix,k in zip(np.ndindex(2,2,2),CUBE)})
        for i,key in enumerate(("bias","offset","token")):
            print(s,p,key,effect(effects[:,i],q))
        for k,l in (("initial","native"),("initial","withheld"),("initial","permuted_scale"),
                    ("initial","reassigned"),("location_only","initial"),("mass_only","zero"),
                    ("location_only","withheld")):
            print(s,p,k,"minus",l,effect(a[p+k][:,0]-a[p+l][:,0],q))
    return a["anchor"],gram


if __name__=="__main__":
    for x,y in zip(*(audit(s) for s in SPLITS[:2])):
        np.testing.assert_allclose(x,y,atol=1e-5)
