"""Check order, profile, geometry and every matched pilot row against the frozen branch."""

import re

import numpy as np

from experiments.conditional_patch_response.verify import DIR as OLD
from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/photo-word-intervention/results"


def audit(s):
    f = DIR/f"words-{s}.json"
    m = read(f)
    prev = read(OLD/f"pilot-{s}.json")
    assert m["branch"]=="research/photo-word-intervention" and m["device"]=="Tesla T4"
    assert m["seed"]==42 and m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["npz_sha256"]==sha(f.with_suffix(".npz"))
    for key,value in m["sources"].items():
        assert value==(prev["sources"][key] if key=="checkpoint" else sha(ROOT/key)),key
    assert (m["queries"],m["photos"])==PROTOCOL[s]
    for key in ("coverage","bank","split","classes","pilot","columns"):
        assert m[key]==prev[key]
    assert max(m["replay"],m["target_error"],m["error"],m["original_error"])<1e-4
    assert m["b1_error"]<2e-6 and m["target_replay"]<2e-4
    with np.load(f.with_suffix(".npz")) as a,np.load(OLD/f"pilot-{s}.npz") as b:
        q = a["class_id"]
        assert (np.bincount(q)==32).all()
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        for output,order,profile in (("order","query","observed"),("profile","observed","query")):
            w = a["photo_"+output]
            np.testing.assert_array_equal(w[:,0],a["photo_"+order][:,0])
            np.testing.assert_allclose(w[:,1:3],a["photo_"+profile][:,1:3],atol=3e-6)
        base = a["photo_observed"]
        for tag in ("observed","query","locations","order","profile"):
            z = a["photo_"+tag]
            assert z.shape==(m["photos"],4) and np.isfinite(z).all()
            assert ((z[:,0]>=0)&(z[:,0]<601)).all()
            print(s,tag,"photo change",np.round([np.mean(z[:,0]!=base[:,0]),*z[:,1:].mean(0)],5))
        for visual in ("original","withheld"):
            original = a[visual+"_observed"]
            np.testing.assert_allclose(original[:,:2],b["combined_"+visual][:,:2],rtol=0,atol=1e-6)
            for tag in ("observed","query","locations","order","profile"):
                key = visual+"_"+tag
                z = a[key]
                assert z.shape==(m["pilot"],9) and np.isfinite(z).all()
                r = m["results"][key]
                np.testing.assert_allclose(100*z[:,:2].mean(0,dtype=float),r["ap_p"])
                assert (z[:,1]==0).sum()==r["misses"] and (z[:,-2]<11).sum()==r["source"]
                assert (z[:,-3]<11).sum()==r["within"]
                print(s,key,np.round(r["ap_p"],4), r["misses"],r["source"],effect(z[:,0]-original[:,0],q))
    return m


def select(info):
    assert info[0]["plan"]==info[1]["plan"]
    both = all(m["results"]["withheld_query"]["ap_p"][0]>m["results"]["withheld_observed"]["ap_p"][0] for m in info)
    def misses(tag):
        return sum(m["results"]["withheld_"+tag]["misses"] for m in info)
    def mean(tag):
        return np.mean([m["results"]["withheld_"+tag]["ap_p"][0] for m in info])
    return both and misses("query") < misses("observed") and mean("query")>max(mean("order"),mean("profile"))


if __name__=="__main__":
    print("Advance",select([audit(s) for s in SPLITS[:2]]))
