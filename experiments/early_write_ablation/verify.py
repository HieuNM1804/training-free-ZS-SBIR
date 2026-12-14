"""Reconstruct every summary, compare with the earlier pilot, check transfer criteria."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.conditional_patch_response.verify import DIR as OLD, CROSS

DIR = ROOT/"docs/results/early-write-ablation/results"
CANONICAL = ROOT/"docs/results/local-lexical-agreement/results"
KEYS = ("original","observed","withheld","mass","positions","key","query")


def report(rows, q, phase):
    for role in ("visual","combined"):
        x = {key:rows[role+"_"+key] for key in KEYS}
        for k, mat in x.items():
            print(phase,role,k,"AP P",np.round(100*mat[:,:2].mean(0,dtype=float),4),
                  "miss", (mat[:,1]==0).sum(),"source",(mat[:,-2]<11).sum(), "within",(mat[:,-3]<11).sum(),
                  "change vs observed", effect(mat[:,0]-x["observed"][:,0],q))
        for k in ("original","observed"):
            delta = lambda col:x["withheld"][:,col]-x[k][:,col]
            print("withheld vs",k,"AP",effect(delta(0),q),"P",effect(delta(1),q),
                  "class margin",effect(delta(3)-delta(4),q,1),"within margin",effect(delta(2)-delta(3),q,1))
            print("source top10",effect((x["withheld"][:,-2]<11).astype(float)-(x[k][:,-2]<11),q))
        for title,j,k in (("mass and location","mass","positions"),("self-key and query","key","query")):
            base = x["observed"][:,0]
            off = x["withheld"][:,0]
            first = x[j][:,0]
            second = x[k][:,0]
            split1 = .5*((first-base)+(off-second))
            split2 = .5*((second-base)+(off-first))
            np.testing.assert_allclose((split1+split2),off-base,atol=1e-6)
            print(title, "AP",effect(split1,q), effect(split2,q),
                  "interaction",effect((off-first)-(second-base),q))


def check(s):
    file = DIR/f"full-{s}.json"
    m = read(file)
    pilot = read(OLD/f"pilot-{s}.json")
    assert (m["queries"],m["photos"]) == PROTOCOL[s]
    assert m["branch"]=="research/early-write-ablation" and m["seed"]==42 and m["device"]=="Tesla T4"
    assert m["anchors"]==4096 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["npz_sha256"] == sha(file.with_suffix(".npz"))
    for k,v in m["sources"].items():
        assert v==(pilot["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    for k in ("queries","photos","coverage","classes","bank","columns","split"):
        assert m[k]==pilot[k]
    assert m["b1_error"]<2e-6 and max(m["replay"],m["original_error"],m["error"])<1e-4
    with np.load(file.with_suffix(".npz")) as a, np.load(OLD/f"pilot-{s}.npz") as b, np.load(
            CROSS/f"cross-{s}.npz") as c:
        pilot_ids, q = a["pilot"],a["class_id"]
        assert len(q)==m["queries"] and (np.bincount(q[pilot_ids])==32).all()
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],c[k])
            np.testing.assert_array_equal(a[k][pilot_ids],b[k])
        np.testing.assert_array_equal(a["query_index"],np.arange(len(q)))
        # A previous structural study used 128-query geometry batches. Quantify the difference.
        # The published local model uses the same 64-query batches as this experiment, with
        # the canonical per-query evaluator for every sketch. It is the primary replay check.
        other = a["combined_original"][:,:2]-c["local_original"]
        print(s,"128-query geometry max",np.max(abs(other),axis=0),"mean pp",100*other.mean(0,dtype=float))
        f = CANONICAL/f"local-full-{s}.npz"
        ref = read(f.with_suffix(".json"))
        assert ref["npz_sha256"]==sha(f) and "agree_first_before" in ref["canonical"]
        with np.load(f) as original:
            for key in ("class_id","query_index"):
                np.testing.assert_array_equal(a[key],original[key])
            x = a["combined_original"][:,:2]
            print(s,"full canonical replay", np.max(abs(x-original["agree_first_before"]),axis=0))
            np.testing.assert_allclose(x,original["agree_first_before"],atol=1e-6,rtol=0)
        for role in ("combined","visual"):
            for key in ("observed","original","withheld"):
                tag = role+"_"+key
                diff = a[tag][pilot_ids,:2]-b[tag][:,:2]
                print(s,tag,"pilot mean change",np.round(100*diff.mean(0,dtype=float),5),
                      "max",np.round(abs(diff).max(0),6),"rows with any change",(diff!=0).any(1).sum())
        for phase,ids in (("pilot",pilot_ids), ("complement",~pilot_ids), ("full",np.ones(len(q),bool))):
            print(s,phase,ids.sum())
            rows = {}
            for role in ("combined","visual"):
                for key in KEYS:
                    tag = role+"_"+key
                    z = rows[tag] = a[tag][ids]
                    assert z.shape==(ids.sum(),9) and np.isfinite(z).all()
                    assert (z[:,-3]>=1).all() and (z[:,-3]<=z[:,-2]).all() and (z[:,-2]<=m["photos"]).all()
                    assert (z[:,:2]>=0).all() and (z[:,:2]<=1.000001).all()
                    r = m["results"][tag][phase]
                    np.testing.assert_allclose(100*z[:,:2].mean(0,dtype=float),r["ap_p"])
                    assert r["misses"]==(z[:,1]==0).sum() and r["source"]==(z[:,-2]<11).sum()
                    assert r["within"]==(z[:,-3]<11).sum()
            if phase!="pilot":
                report(rows,q[ids],phase)
    return m


def decision(ms):
    assert ms[0]["plan"]==ms[1]["plan"]
    def ap(m,mode,tag,phase="full"):
        return m["results"][mode+"_"+tag][phase]["ap_p"][0]
    def source(tag):
        return np.mean([m["results"]["combined_"+tag]["full"]["source"]/m["queries"] for m in ms])
    vision = all(ap(m,"visual","withheld","complement")>ap(m,"visual","observed","complement") for m in ms)
    combined = all(ap(m,"combined","withheld")>max(75.,ap(m,"combined","original"),
                                                    ap(m,"combined","observed")) for m in ms)
    hit = source("withheld")>=source("original")
    print("Visual hypothesis", vision, "combined", combined, "source", hit, "transfer",combined and hit)
    return combined and hit


def replay(s, lock=None):
    path = DIR/f"replay-{s}.json"
    ref = CANONICAL/f"local-full-{s}.json"
    m, older = read(path), read(ref)
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["branch"]=="research/early-write-ablation"
    assert m["npz_sha256"]==sha(path.with_suffix(".npz")) and m["lock"]==lock
    assert re.fullmatch("[0-9a-f]{40}",m["commit"]) and max(m["errors"].values())<5e-4
    assert (m["queries"],m["photos"])==PROTOCOL[s]
    for k in ("classes","coverage","bank","split"):
        assert older[k]==m[k]
    for k,v in m["sources"].items():
        assert v==(read(OLD/"pilot-sketchy_1.json")["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    if lock is not None:
        frozen = read(DIR/"transfer-lock.json")
        assert frozen["sources"]==m["sources"] and frozen["commit"]==m["commit"]
        assert frozen["method"]=="combined_withheld" and frozen["config"]=="601/10/601/30"
        assert frozen["reports"] == {k:sha(DIR/f"full-{k}.json") for k in SPLITS[:2]}
    with np.load(path.with_suffix(".npz")) as a,np.load(ref.with_suffix(".npz")) as old:
        assert older["npz_sha256"]==sha(ref.with_suffix(".npz"))
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],old[k])
        q = a["class_id"]
        for name in ("combined_original","combined_withheld"):
            x = a[name]
            r = m["results"][name]
            assert len(q)==len(x)==m["queries"] and np.isfinite(x).all()
            np.testing.assert_allclose(100*x[:,:2].mean(0,dtype=float),r["ap_p"])
            assert r["misses"]==(x[:,1]==0).sum()
            if lock is None:
                with np.load(DIR/f"full-{s}.npz") as b:
                    np.testing.assert_array_equal(a["source_id"],b["source_id"])
                    delta = x[:,:2]-b[name][:,:2]
                    print(s,name,"pixel minus full in pp",100*delta.mean(0,dtype=float),
                          "max",abs(delta).max(0),"source flips",np.sum((x[:,-2]<11)!=(b[name][:,-2]<11)))
                    assert r["source"]==(x[:,-2]<11).sum() and r["within"]==(x[:,-3]<11).sum()
            print(s,"replay",name,r)
        y = a["combined_withheld"][:,0]-a["combined_original"][:,0]
        print(s,"replay change vs control",effect(y,q),"canonical baseline difference pp",
              100*(a["combined_original"][:,:2]-old["agree_first_before"]).mean(0,dtype=float))


if __name__=="__main__":
    transfer = decision([check(s) for s in SPLITS[:2]])
    for s in SPLITS[:2]:
        replay(s)
    if transfer:
        replay("tuberlin",sha(DIR/"transfer-lock.json"))
