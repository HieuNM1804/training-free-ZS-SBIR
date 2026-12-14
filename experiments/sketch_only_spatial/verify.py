"""Paired decompositions and within-source spread slopes with the photo side exactly fixed."""

import numpy as np

from experiments.sketch_centering.verify import DIR as LOC,slope
from experiments.spatial_prior_test.verify import DIR as PR
from experiments.static_patch_read.verify import ROOT,DIR as OLD,SPLITS,read,sha,effect,summary

DIR = ROOT/"docs/results/sketch-only-spatial/results"


def check(s):
    p = DIR/f"side-{s}.json"
    m,before = read(p),read(OLD/f"full-{s}.json")
    assert m["branch"]=="research/sketch-only-spatial" and m["commit"]=="ee2c13d4b0d54d158124ae9e6d6ea4fa742359e1"
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["npz_sha256"]==sha(p.with_suffix(".npz"))
    assert max(m["b1_error"],m["replay"])<1e-4 and m["order"]==["native","prior","residual","static"]
    for k in ("classes","coverage","bank","anchors","queries","photos","split","columns"):
        assert m[k]==before[k]
    for k,h in m["sources"].items():
        assert h==(before["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(OLD/f"full-{s}.npz") as b, np.load(
            PR/f"prior-{s}.npz") as prior,np.load(LOC/f"centering-{s}.npz") as positions:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],positions[k])
        np.testing.assert_allclose(a["center"],prior["center"][0],atol=1e-6)
        g,q = a["source_id"],a["class_id"]
        x,w = positions["sketch"][:,2],positions["sketch"][:,3]
        for k,r in m["results"].items():
            assert len(a[k])==len(q)
            summary(a[k],r)
            print(s,k,np.round(r["ap_p"],5),r["source"],r["misses"])
        for label in ("visual_","combined_"):
            old = b[label+"static"].astype(float)
            diff = np.abs(a[label+"static"][:,:2]-old[:,:2])
            print(s,label,"replay errors",diff.max(0),diff.mean(0))
            assert diff.mean(0).max()<1e-5 and diff[:,0].max()<.01 and diff[:,1].max()<.010001
            u,p,r,v = [a[label+k][:,0].astype(float) for k in m["order"]]
            mean,other = ((p-u)+(v-r))/2,((r-u)+(v-p))/2
            np.testing.assert_allclose(v-u,mean+other,atol=1e-10)
            for k,y in (("prior",mean),("remaining",other),("total",v-u),
                        ("remainder_sides",u-b[label+"conditional"][:,0])):
                print(s,label,k,"AP",effect(y,q),"spread",slope(w,100*y,q,g,x),
                      "offset",slope(x,100*y,q,g,w))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
