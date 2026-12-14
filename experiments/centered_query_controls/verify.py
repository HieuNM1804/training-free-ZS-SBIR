"""Paired geometry checks and full factorial accounting for query changes."""

import re

import numpy as np

from experiments.last_query_geometry.verify import increments
from experiments.last_query_specificity.verify import DIR as PREV
from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/centered-query-controls/results"
CUBE = ("original","direction","radius","radius_direction","center","center_direction","center_radius","query")
OTHER = ("fixed_ratio","permuted","opposite")


def audit(s):
    path = DIR/f"radius-{s}.json"
    m,ref = read(path),read(PREV/f"specificity-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/centered-query-controls"
    assert m["anchors"]==4096 and m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(path.with_suffix(".npz"))
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==ref[k]
    for k,h in m["sources"].items():
        assert h==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path.with_suffix(".npz")) as a, np.load(PREV/f"specificity-{s}.npz") as b:
        ids,q = a["query_index"],a["class_id"]
        np.testing.assert_array_equal(ids,b["query_index"])
        for k in ("class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k][ids])
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        z = a["stats"].astype(float)
        orig = np.concatenate([b["anchors"],b["sketch"][ids],b["photo"]]).astype(float)
        assert z.shape==(4096+len(q)+m["photos"],6) and np.isfinite(z).all()
        np.testing.assert_allclose(z[:,:2],orig[:,:2],atol=1.2e-5)
        assert z[:,3:].min()>=0 and z[:,3:].max()<1e-5 and (abs(z[:,2])<=1).all()
        np.testing.assert_allclose((z[:,0]-z[:,1])**2+2*z[:,0]*z[:,1]*(1-z[:,2]),orig[:,4],
                                   atol=2e-4,rtol=1e-5)
        moments = (z[:4096,:2]**2).mean(0)
        np.testing.assert_allclose(moments,m["moments"],rtol=1e-6)
        np.testing.assert_allclose((moments[1]/moments[0])**.5,m["ratio"],rtol=1e-6)
        for label,x in zip(("seen","sketch","photo"),np.split(z,(4096,4096+len(q)))):
            angle = np.degrees(np.arccos(x[:,2]))
            print(s,label,"ratio",np.mean(x[:,1]/x[:,0]),"angle",angle.mean(),np.percentile(angle,[5,50,95]))
        for k,l in (("original","native"),("query","query")):
            np.testing.assert_allclose(a[k][:,:2],b[l][:,:2],atol=1e-4)
            np.testing.assert_array_equal(a[k][:,-2]<11,b[l][:,-2]<11)
        for k in CUBE+OTHER:
            y,stats = a[k],m["results"][k]
            assert y.shape==(len(q),9) and np.isfinite(y).all()
            np.testing.assert_allclose(100*y[:,:2].mean(0,dtype=float),stats["ap_p"])
            assert (y[:,1]==0).sum()==stats["misses"] and (y[:,-2]<11).sum()==stats["source"]
            print(s,k,np.round(stats["ap_p"],4),stats["source"],stats["misses"],
                  "query minus this",effect(a["query"][:,0]-y[:,0],q))
        parts = increments({ix:a[k][:,0].astype(float) for ix,k in zip(np.ndindex(2,2,2),CUBE)})
        for i,label in enumerate(("center","radius","direction")):
            print(s,"contribution",label,effect(parts[:,i],q))
        print(s,"actual radius vs fixed ratio",effect(a["center_radius"][:,0]-a["fixed_ratio"][:,0],q))
        print(s,"radius-direction interaction at old mean",effect(
             a["radius_direction"][:,0]-a["radius"][:,0]-a["direction"][:,0]+a["original"][:,0],q))
        return z[:4096]


if __name__=="__main__":
    np.testing.assert_allclose(*[audit(s) for s in SPLITS[:2]],atol=1e-5)
