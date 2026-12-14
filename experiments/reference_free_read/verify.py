"""Check that the same strong B1, dictionary, rows and evaluator were used without anchors."""

import numpy as np

from experiments.static_patch_read.verify import ROOT,DIR as OLD,CANONICAL,SPLITS,read,sha,effect,summary

DIR = ROOT/"docs/results/reference-free-read/results"


def verify(s):
    path = DIR/f"clean-{s}.json"
    m,previous = read(path),read(OLD/f"full-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/reference-free-read"
    assert m["commit"]=="b3c986703abe487175c34271b746a54c499844af" and m["seed"]==42
    assert (m["anchors"],m["k"],m["beta"])==(0,601,30) and m["fold_error"]<1e-5
    assert m["npz_sha256"]==sha(path.with_suffix(".npz"))
    for k in ("split","queries","photos","columns","coverage","classes"):
        assert m[k]==previous[k]
    for k,h in m["sources"].items():
        assert h==(previous["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path.with_suffix(".npz")) as a,np.load(CANONICAL/f"comparison-{s}.npz") as b,np.load(
            OLD/f"full-{s}.npz") as c:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],c[k])
        q = a["class_id"]
        assert len(q)==m["queries"]
        for k,l in (("b1","B1-601"),("overlap","raw-word"),("b1_overlap","raw-word-times-B1")):
            np.testing.assert_allclose(a[k][:,:2],b[l],atol=5e-7,rtol=0)
        for name,r in m["results"].items():
            assert len(a[name])==len(q)
            summary(a[name],r)
            print(s,name,np.round(r["ap_p"],4),r["source"],r["misses"])
        for mode in ("visual","pair","joint"):
            y,x = a["static_"+mode],a["native_"+mode]
            print(s,mode,"vs native",effect(y[:,0]-x[:,0],q))
        for k in ("native","static"):
            print(s,"add seen to",k,effect(c["visual_"+k][:,0]-a[k+"_visual"][:,0],q))
        print(s,"additional gain over overlap",effect(a["static_joint"][:,0]-a["b1_overlap"][:,0],q))
        def ap(k):
            return m["results"][k]["ap_p"][0]
        return ap("static_joint")>max(75.,ap("b1_overlap"),ap("native_joint"))


if __name__=="__main__":
    tests=[verify(s) for s in SPLITS[:2]]
    print("transfer eligible",all(tests))
    assert tests==[True,False]
