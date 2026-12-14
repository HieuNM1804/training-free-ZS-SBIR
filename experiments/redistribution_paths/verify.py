"""Validate intervened endpoints and separate the effect of deleting self and amplifying patches."""

import numpy as np

from experiments.cls_redistribution_control.verify import DIR as OLD,ROOT,SPLITS,sha,read,effect,summary

DIR = ROOT/"docs/results/redistribution-paths/results"


def check(s):
    p = DIR/f"path-{s}.json"
    m,old = read(p),read(OLD/f"ar-{s}.json")
    assert m["branch"]=="research/redistribution-paths" and m["commit"]=="5b7ab5ee219c8b7f79b3c7faade5c580dde4c28e"
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["npz_sha256"]==sha(p.with_suffix(".npz"))
    assert m["error"]<1e-4 and m["anchors"]==0
    assert m["axes"]==["initial_query","remove_self","expand_patches","bypass_mlp"]
    for k in ("classes","coverage","queries","photos","split","columns"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(OLD/f"ar-{s}.npz") as b:
        ids,q = a["query_index"],a["class_id"]
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k][ids])
        for role,n in (("sketch",m["queries"]),("photo",m["photos"])):
            z = a[role].astype(float)
            assert z.shape==(n,2,10) and np.isfinite(z).all()
            assert (z[:,:,0]>=0).all() and (z[:,:,0]<=1).all() and (abs(z[:,:,[4,7,8,9]])<=1.00001).all()
            np.testing.assert_allclose(z[:,:,6]**2,z[:,:,1]**2+z[:,:,3]**2+2*z[:,:,1]*z[:,:,3]*z[:,:,4],
                                       rtol=2e-5,atol=1e-5)
            print(s,role,"means",np.round(z.mean(0),5))
        for name,target in (("0000","original"),("0110","redistributed"),("1000","initial"),("1110","static")):
            d = abs(a["path_"+name][:,:2]-b["cls_"+target][ids,:2])
            print(s,"replication",name,d.max(0),d.mean(0))
            assert d.mean(0,dtype=float).max()<2e-5 and d[:,0].max()<.01 and d[:,1].max()<.010001
        data = {}
        for ix in np.ndindex(2,2,2,2):
            key = "path_%d%d%d%d"%ix
            col = a[key]
            assert len(col)==len(q)
            r = m["results"][key]
            summary(col,r)
            data[ix] = col[:,0].astype(float)
            x,y,g,c,v,bias,fraction = r["geometry"]
            assert 0<=fraction<=1 and 0<=x<=1 and 0<=y<=1 and 0<=bias<=v
            np.testing.assert_allclose(x*x+y*y-2*c,g*g,atol=1e-10)
            np.testing.assert_allclose(bias/v,fraction)
            print(s,key,np.round(r["ap_p"],4),"gap",round(g,4),"shared",round(fraction,5))
        for i in (0,1):
            for j in (0,1):
                u,e,r,v = [data[i,k,l,j] for k,l in np.ndindex(2,2)]
                mute,boost = ((r-u)+(v-e))/2,((e-u)+(v-r))/2
                np.testing.assert_allclose(mute+boost,v-u,atol=1e-10)
                print(s,"fixed",i,"bypass",j,"mute",effect(mute,q),"boost",effect(boost,q),
                      "interaction",effect(v-e-r+u,q),"total",effect(v-u,q))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
