"""Compare the published redistribution step with fixed-Q under the same cosine evaluation."""

import numpy as np

from experiments.static_patch_read.verify import ROOT,SPLITS,read,sha,effect,summary
from experiments.reference_free_read.verify import DIR as OLD
from experiments.last_query_geometry.verify import increments

DIR = ROOT/"docs/results/cls-redistribution-control/results"
TAGS = ("original","redistributed","initial","static")


def check(s):
    p = DIR/f"ar-{s}.json"
    m,before = read(p),read(OLD/f"clean-{s}.json")
    assert m["branch"]=="research/cls-redistribution-control" and m["commit"]=="24e2a19ea0cfd330d2e2fc160967407cb0b89e70"
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["npz_sha256"]==sha(p.with_suffix(".npz"))
    assert m["error"]<1e-5 and m["replay"]<1e-4 and m["anchors"]==0
    for k in ("classes","coverage","queries","photos","split","columns"):
        assert m[k]==before[k]
    for k,h in m["sources"].items():
        assert h==(before["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(OLD/f"clean-{s}.npz") as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"]
        for k,r in m["results"].items():
            assert len(a[k])==len(q)
            summary(a[k],r)
            print(s,k,np.round(r["ap_p"],5),r["source"],r["misses"])
        for k,l in (("patch_original","native_visual"),("patch_static","static_visual")):
            d = np.abs(a[k][:,:2]-b[l][:,:2])
            print(s,k,"prior replay errors",d.max(0),d.mean(0))
            assert d.mean(0).max()<1e-5 and d[:,0].max()<.01 and d[:,1].max()<.010001
        cube = {}
        for i,prefix in enumerate(("cls_","patch_")):
            u,v,x,y = [a[prefix+k][:,0].astype(float) for k in TAGS]
            for tag,d in (("AR alone",v-u),("fixed over AR",y-v),("fixed with self",x-u),("interaction",y-v-x+u)):
                print(s,prefix,tag,effect(d,q))
            for j,k in np.ndindex(2,2):
                cube[i,j,k] = (u,v,x,y)[2*j+k]
        parts = increments(cube)
        for i,k in enumerate(("readout","fixed","AR")):
            print(s,"contribution",k,effect(parts[:,i],q))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
