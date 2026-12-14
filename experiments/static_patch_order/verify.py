"""Attribution by domain, sorted logit profile, and exact within-head patch ordering."""

import numpy as np

from experiments.last_query_geometry.verify import increments
from experiments.static_patch_read.verify import DIR as PRIOR,ROOT,SPLITS,effect,read,sha,summary

DIR = ROOT/"docs/results/static-patch-order/results"


def check(s):
    p = DIR/f"order-{s}.json"
    m,old = read(p),read(PRIOR/f"full-{s}.json")
    assert m["branch"]=="research/static-patch-order" and m["device"]=="Tesla T4"
    assert m["commit"]=="509abc1703541d3c637c8964818e65f11399e2ac" and m["seed"]==42
    assert m["npz_sha256"]==sha(p.with_suffix(".npz")) and max(m["replay"],m["b1_error"])<1e-4
    assert m["order"]==["sketch","photo","reference"]
    for k in ("split","classes","coverage","queries","photos","columns","bank","anchors"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(PRIOR/f"full-{s}.npz") as b:
        q = a["class_id"]
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k][b["pilot"]])
        for role,n in (("anchor",4096),("sketch",len(q)),("photo",m["photos"])):
            z = a[role].astype(float)
            assert z.shape==(n,10) and np.isfinite(z).all()
            assert (abs(z[:,:2])<=1.000001).all() and (z[:,2:]>=0).all() and (z[:,2]<=1).all()
            assert (z[:,5:7]<=np.log(49)+1e-6).all() and (z[:,7:]<=1.000001).all()
            print(s,role,np.round(z.mean(0),5))
        for k,r in m["results"].items():
            assert len(a[k])==len(q)
            summary(a[k],r)
        for mode in ("visual_","combined_"):
            x = {}
            for idx in np.ndindex(2,2,2):
                x[idx] = a[mode+"%d%d%d"%idx][:,0].astype(float)
            for left,right in (("000","conditional"),("111","static")):
                diff = a[mode+left][:,:2]-b[mode+right][b["pilot"],:2]
                assert abs(diff[:,0]).max()<.001 and abs(diff[:,1]).max()<.00501
                assert abs(diff).mean(0,dtype=float).max()<1e-5
            total = increments(x)
            for i,k in enumerate(m["order"]):
                print(s,mode,k,effect(total[:,i],q))
            base,final = x[0,0,0],x[1,1,1]
            for l,r in (("new_order","new_profile"),("new_unit","new_scale")):
                first,second = (a[mode+k][:,0].astype(float) for k in (l,r))
                left = ((first-base)+(final-second))/2
                right = ((second-base)+(final-first))/2
                np.testing.assert_allclose(left+right,final-base,atol=1e-12)
                print(s,mode,l,effect(left,q),r,effect(right,q))
            print(s,mode,"total",effect(final-base,q))
        return a["anchor"]


if __name__=="__main__":
    np.testing.assert_allclose(*[check(s) for s in SPLITS[:2]],atol=1e-5)
