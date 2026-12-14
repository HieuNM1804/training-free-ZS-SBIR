"""Reproduce the crossed lexical contrasts and compare both photo probability implementations."""

import numpy as np

from experiments.last_query_geometry.verify import increments
from experiments.static_patch_read.verify import ROOT,SPLITS,read,sha,effect,summary
from experiments.reference_free_read.verify import DIR as SIMPLE
from experiments.static_score_attribution.verify import DIR as PILOT

DIR = ROOT/"docs/results/local-without-anchors/results"
ORIGINAL = {"tf_sbir/local_without_anchors.py":"6df8e01154fa11d626c588056f41c8740160407d9c8d9d859d3e7949dafa5a14",
            "experiments/local_without_anchors/study.py":"b4de276e24a4932e010acfcbc84cb5ff49e4224dfd79bafb5e8335af20169433"}


def verify(s,first=False):
    p = DIR/(("local-" if first else "aligned-")+s+".json")
    m,old = read(p),read(SIMPLE/f"clean-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/local-without-anchors" and m["seed"]==42
    assert m["commit"]==("fc3180c0c5988e96438c0673a510b205fc939180" if first else "2886f44593665f8b5fcf955691f7d3201257d569")
    assert m["npz_sha256"]==sha(p.with_suffix(".npz")) and max(m["errors"].values())<5e-4
    assert m["order"]==["reflection","local","prior"] and m["prior_beta"]==10
    for k in ("classes","queries","photos","coverage","k","beta","split","anchors","columns"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        if first and k in ORIGINAL:
            assert h==ORIGINAL[k]
        else:
            assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(p.with_suffix(".npz")) as a,np.load(SIMPLE/f"clean-{s}.npz") as b,np.load(
            PILOT/f"score-{s}.npz") as c:
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k][c["query_index"]],c[k])
        q = a["class_id"]
        for k,l in (("B1","b1"),("000","static_joint")):
            d = abs(a[k][:,:2]-b[l][:,:2])
            assert d[:,0].max()<.003 and d[:,1].max()<.010001 and d.mean(0,dtype=float).max()<3e-6
        e = abs(a["111"][c["query_index"],:2]-c["score_1000"][:,:2])
        assert e.max()<.0002 and e.mean(0,dtype=float).max()<2e-6
        for tag,r in m["results"].items():
            assert len(a[tag])==len(q)
            summary(a[tag],r)
            if not first:
                print(s,tag,np.round(r["ap_p"],4),r["misses"],r["source"])
        if first:
            with np.load(DIR/f"aligned-{s}.npz") as aligned:
                for k in m["results"]:
                    d = abs(a[k][:,:2]-aligned[k][:,:2])
                    assert d[:,0].max()<.003 and d[:,1].max()<.00501
                    if k=="111":
                        print("Numerical variant",d.max(0),d.mean(0,dtype=float))
            return
        for metric,fn in (("AP",lambda v:v[:,0].astype(float)),("hit",lambda v:(v[:,1]>0).astype(float))):
            values = {idx:fn(a["%d%d%d"%idx]) for idx in np.ndindex(2,2,2)}
            parts = increments(values)
            for j,name in enumerate(m["order"]):
                print(s,metric,name,effect(parts[:,j],q))
        print(s,"vs B1",effect(a["111"][:,0]-a["B1"][:,0],q))
        def ap(k):
            return m["results"][k]["ap_p"][0]
        return ap("111")>75 and ap("111")>ap("000") and ap("111")-ap("B1")>=5


if __name__=="__main__":
    verify(SPLITS[1],True)
    tests = [verify(s) for s in SPLITS[:2]]
    assert tests==[True,False]
    print("Transfer",all(tests))
