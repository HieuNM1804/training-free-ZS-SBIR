"""Reconstruct positional agreement, including the similarity to different images of the same class."""

import numpy as np

from experiments.static_patch_read.verify import ROOT,DIR as OLD,SPLITS,read,sha,effect

DIR = ROOT/"docs/results/paired-patch-support/results"
NAMES = ("detail","multiplier","native","static","native_attention","static_attention","cls_offset")


def check(s):
    p = DIR/f"support-{s}.json"
    m,prior = read(p),read(OLD/f"full-{s}.json")
    assert m["branch"]=="research/paired-patch-support" and m["commit"]=="5bb3799534ad3e3c28e0cd574f9bdf4137f89768"
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["anchors"]==0
    assert tuple(m["maps"])==NAMES and m["npz_sha256"]==sha(p.with_suffix(".npz"))
    for k in ("classes","queries","photos","coverage","split"):
        assert m[k]==prior[k]
    for k,h in m["sources"].items():
        assert h==(prior["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(OLD/f"full-{s}.npz") as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q = a["class_id"]
        for role in ("sketch","photo"):
            gram = a[role]
            np.testing.assert_allclose(gram,gram.T,atol=1e-10)
            assert np.linalg.eigvalsh(gram).min()>-1e-8
            assert (gram.diagonal()<=1.00001).all() and (gram.diagonal()>.999).all()
            print(s,role,"detail and multiplier",np.round(gram[:2],5))
        assert len(m["results"])==15
        for k,r in m["results"].items():
            z = a[k]
            assert z.shape==(len(q),7) and np.isfinite(z).all()
            assert (abs(z[:,:3])<1.00001).all() and (z[:,4]>=1).all() and (z[:,4]<=z[:,5]).all()
            assert (z[:,5]<=m["photos"]).all()
            np.testing.assert_allclose(z.mean(0,dtype=float),r["means"])
            assert (z[:,5]<11).sum()==r["full"] and (z[:,4]<11).sum()==r["within"]
            print(s,k,np.round(r["means"][:4],5),r["full"],r["within"])
        for init,target in (("detail__native","detail__static"),("detail__native_attention","detail__static_attention"),
                            ("native__native","static__static"),("native_attention__native_attention",
                                                               "static_attention__static_attention")):
            d = a[target].astype(float)-a[init]
            for metric,v in (("source",d[:,0]),("same",d[:,1]),("other",d[:,2]),("gap",d[:,0]-d[:,1]),
                             ("win",d[:,3]),("class",d[:,1]-d[:,2])):
                print(s,target,metric,effect(v,q,1))
            hits = (a[target][:,5]<11).astype(float)-(a[init][:,5]<11)
            print(s,target,"top-10",effect(hits,q))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
