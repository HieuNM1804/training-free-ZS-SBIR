"""Check the fixed pilot, audit untouched control rows and evaluate the prespecified direction."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/conditional-patch-response/results"
OLD = ROOT/"docs/results/local-lexical-agreement/results"
CROSS = ROOT/"docs/results/patch-relation-geometry/results"
KEYS = ("response", "mass", "positions", "observed", "withheld", "original")


def check(s):
    f = DIR/f"pilot-{s}.json"
    m = read(f)
    ref = read(CROSS/f"cross-{s}.json")
    assert m["branch"] == "research/conditional-patch-response" and m["device"] == "Tesla T4"
    assert m["seed"] == 42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["anchors"]==4096 and m["norms"] == list(KEYS[:-1])
    for k,v in m["sources"].items():
        assert v == (ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    for k in ("queries","photos","coverage","classes","bank"):
        assert m[k]==ref[k]
    assert (m["queries"],m["photos"])==PROTOCOL[s]
    assert m["npz_sha256"]==sha(f.with_suffix(".npz"))
    assert m["b1_error"] < 2e-6 and max(m["error"],m["replay"],m["original_error"]) < 1e-4
    with np.load(f.with_suffix(".npz")) as a, np.load(OLD/f"local-{s}.npz") as b, np.load(
            CROSS/f"cross-{s}.npz") as c:
        ids, q = a["query_index"], a["class_id"]
        assert len(ids)==len(np.unique(ids))==m["pilot"] and (np.bincount(q)==32).all()
        np.testing.assert_array_equal(ids,b["query_index"])
        np.testing.assert_array_equal(q,b["class_id"])
        np.testing.assert_array_equal(c["source_id"][ids],a["source_id"])
        np.testing.assert_allclose(a["combined_original"][:,:2],b["agree_first_before"],atol=1e-6)
        for name,n in (("query_norm",len(q)),("photo_norm",m["photos"])):
            v = a[name]
            assert v.shape == (n,5) and (v>0).all() and np.isfinite(v).all()
            # m_off - m_on = response = mass + location. Both triangle constraints must hold.
            for j,k in ((1,2),(3,4)):
                assert (v[:,0]+1e-4 >= abs(v[:,j]-v[:,k])).all()
                assert (v[:,0] <= v[:,j]+v[:,k]+1e-4).all()
            print(s,name,"mean lengths",np.round(v.mean(0,dtype=float),4))
        for mode in ("combined","visual"):
            orig = a[mode+"_original"]
            for key in KEYS:
                tag = mode+"_"+key
                r = m["results"][tag]
                x = a[tag]
                assert x.shape == (len(q),9) and np.isfinite(x).all()
                assert (x[:,-3]>=1).all() and (x[:,-3]<=x[:,-2]).all() and (x[:,-2]<=m["photos"]).all()
                np.testing.assert_allclose(100*x[:,:2].mean(0,dtype=float),r["ap_p"])
                assert r["misses"]==(x[:,1]==0).sum() and r["source"]==(x[:,-2]<11).sum()
                assert r["within"]==(x[:,-3]<11).sum()
                print(s,tag,np.round(r["ap_p"],4),r["misses"],r["source"],r["within"],
                      "AP vs original",effect(x[:,0]-orig[:,0],q))
            print(s,mode,"AP response vs observed",effect(a[mode+"_response"][:,0]-a[mode+"_observed"][:,0],q))
    return m


if __name__=="__main__":
    info = [check(s) for s in SPLITS[:2]]
    assert info[0]["plan"] == info[1]["plan"]
    def mean(key):
        return np.mean([m["results"]["combined_"+key]["ap_p"][0] for m in info])
    def hit(key):
        return np.mean([m["results"]["combined_"+key]["source"]/m["pilot"] for m in info])
    print("Advance", all(m["results"]["combined_response"]["ap_p"][0]>75 for m in info)
          and mean("response") > max(mean("original"),mean("observed")) and hit("response")>=hit("original"))
