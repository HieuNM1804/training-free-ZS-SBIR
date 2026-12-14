"""Check matched radial controls and paired ranking changes on every pilot sketch."""

import re

import numpy as np

from experiments.static_patch_read.verify import ROOT,DIR as FULL,SPLITS,sha,read,effect,summary
from experiments.paired_patch_support.verify import DIR as MAPS

DIR = ROOT/"docs/results/static-spatial-bias/results"
KEYS = ("native","static","radial","within","permuted_radial","permuted_within")


def verify(f,s,keys,name):
    m,ref = read(f),read(FULL/f"full-{s}.json")
    assert m["npz_sha256"]==sha(f.with_suffix(".npz")) and m["device"]=="Tesla T4"
    assert m["branch"]=="research/"+name and m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["peak"]<1e-5 and max(m["replay"],m["b1_error"])<1e-4
    assert tuple(m["order"])==keys
    for k in ("classes","queries","photos","coverage","split","anchors","bank","columns"):
        assert m[k]==ref[k]
    for k,h in m["sources"].items():
        assert h==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(f.with_suffix(".npz")) as raw:
        a = {k:raw[k] for k in raw.files}
    ids,q = a["query_index"],a["class_id"]
    with np.load(FULL/f"full-{s}.npz") as b,np.load(MAPS/f"support-{s}.npz") as c:
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k][b["pilot"]])
            np.testing.assert_array_equal(a[k],c[k][ids])
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for k,v in (("native","conditional"),("static","static")):
            for label in ("visual_","combined_"):
                d = a[label+k][:,:2]-b[label+v][ids,:2]
                assert abs(d).mean(0,dtype=float).max()<1e-5 and abs(d[:,0]).max()<.001 and abs(d[:,1]).max()<.00501
            np.testing.assert_allclose(a["layout_"+k][:,:4],c["detail__"+k+"_attention"][ids,:4],atol=1e-5)
    for k in keys:
        for label in ("visual_","combined_","layout_"):
            data,stats = a[label+k],m["results"][label+k]
            assert len(data)==len(q) and np.isfinite(data).all()
            if label=="layout_":
                np.testing.assert_allclose(data.mean(0,dtype=float),stats["mean"])
            else:
                summary(data,stats)
    return a,m


def metrics(a,k):
    z = a["layout_"+k].astype(float)
    return dict(visual=a["visual_"+k][:,0].astype(float),combined=a["combined_"+k][:,0].astype(float),
                source=z[:,0],same=z[:,1],gap=z[:,0]-z[:,1],win=z[:,3])


def check(s):
    a,m = verify(DIR/f"position-{s}.json",s,KEYS,"static-spatial-bias")
    q = a["class_id"]
    vals = [metrics(a,k) for k in KEYS]
    for k in vals[0]:
        x,y,r,w,p,t = [v[k] for v in vals]
        scale = 100 if k in ("visual","combined","win") else 1
        print(s,k,"values",np.round([scale*v.mean() for v in (x,y,r,w,p,t)],5))
        def delta(left,right):
            radial = ((left-x)+(y-right))/2
            within = ((right-x)+(y-left))/2
            np.testing.assert_allclose(radial+within,y-x,atol=1e-12)
            return radial,within
        radial,within = delta(r,w)
        perm,_ = delta(p,t)
        print(s,k,"radial",effect(radial,q,scale),"within",effect(within,q,scale),
              "radial minus permuted",effect(radial-perm,q,scale))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
