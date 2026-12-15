"""Paired inference against stronger controls, with five declared AP contrasts."""

import csv
import io
import sys

import numpy as np

from experiments.fixed_prefix_routing.verify import ROOT, DIR, read, sha, plan
from experiments.fixed_prefix_routing.verify_replay import SPLITS, LOCK as PREVIOUS, effect


KEYS = ("b1","raw","product","local_text","raw_geometry","previous","filters","full")
MAIN = (("full","b1"),("full","raw"),("full","product"),("filters","previous"),("full","filters"))
LOCK = DIR/"comparison-lock.json"
COMMIT = "c6972cfcdd621f4c8e62a9cd40c151fbcd154acd"


def check(s):
    f = DIR/f"compare-{s}.npz"
    historical = DIR/f"explicit-{s}.npz"
    m,r = (read(p.with_suffix(".json")) for p in (f,historical))
    assert m["commit"]==COMMIT and m["plan"]==plan("compare.py")
    assert m["reference"]==sha(historical.with_suffix(".json"))
    assert m["npz_sha256"]==sha(f) and r["npz_sha256"]==sha(historical)
    assert m["keys"]==list(KEYS)
    script = "experiments/fixed_prefix_routing/compare.py"
    assert m["sources"]=={**r["sources"],script:sha(ROOT/script)}
    for k in ("classes","coverage","seed","split","queries","photos","anchors","bank","branch","text","device"):
        assert m[k]==r[k]
    if s=="tuberlin":
        lock = read(LOCK)
        assert lock["replay_lock"]==sha(PREVIOUS)
        assert sha(LOCK)==m["lock"]
        assert lock["reports"]=={f"compare-{t}.json":sha(DIR/f"compare-{t}.json") for t in SPLITS[:2]}
        for k in ("sources","commit","plan"):
            assert lock[k]==m[k]
    else:
        assert m["lock"] is None
    with np.load(f) as a,np.load(historical) as ref:
        labels = a["class_id"]
        for k in ("query_index","class_id"):
            np.testing.assert_array_equal(a[k],ref[k])
        if s!="tuberlin":
            np.testing.assert_array_equal(a["source_id"],ref["source_id"])
            with np.load(DIR/f"role-{s}.npz") as role:
                np.testing.assert_array_equal(labels,role["class_id"])
                np.testing.assert_allclose(a["raw"][:,:2],role["swap7"][:,:2],atol=1e-6)
        scores = {}
        for k in KEYS:
            x = a[k].astype(float)
            assert len(x)==m["queries"] and np.isfinite(x).all()
            row = m["results"][k]
            np.testing.assert_allclose(x[:,:2].mean(0)*100,row["ap_p"])
            assert (x[:,1]==0).sum()==row["misses"]
            if s!="tuberlin":
                assert (x[:,7]<11).sum()==row["source"]
                np.testing.assert_allclose(x[:,5].mean(),row["win"])
            print(s,k,np.round(row["ap_p"],6),row["misses"],row.get("source",""),
                  round(row["win"]*100,4) if "win" in row else "")
            if k in ("b1","filters","full"):
                original = ref[dict(b1="explicit_b1",filters="explicit_filters",full="explicit_conditional")[k]]
                err = abs(x[:,:2]-original[:,:2])
                np.testing.assert_allclose(row["mean_error"],err.mean(0))
                np.testing.assert_allclose(row["max_error"],err.max(0))
                print("replay",k,err.mean(0),err.max(0))
                if k=="b1":
                    # Use the strict per-row cosine B1 in the main comparison.
                    assert err.mean(0).max()<2e-5 and err.max()<.010001
                else:
                    assert err.max()<1e-6
                x = original.astype(float)
            scores[k] = x
        for k,t in MAIN:
            print(s,k,t,"AP",effect(scores[k][:,0]-scores[t][:,0],labels))
            if s!="tuberlin" and t!="b1":
                print("source win",effect(scores[k][:,5]-scores[t][:,5],labels))
        u = np.stack([scores[k][:,0] for k in KEYS],axis=1)
        return np.asarray(m["classes"])[labels],u*100


def inference(records):
    # Same named classes share resampling weights within Sketchy. TU remains separate.
    names = [np.array(["tu/"+v for v in x]) if i==2 else x for i,(x,_) in enumerate(records)]
    groups = np.unique(np.concatenate(names))
    n = len(groups)
    assert n==(72 if len(records)==3 else 42)
    rng = np.random.default_rng(42)
    boot = rng.multinomial(n,np.full(n,1/n),size=5000)
    weights = np.vstack((np.ones(n),1-np.eye(n),boot))
    by_split = []
    for ids,(_,values) in zip(names,records,strict=True):
        j = np.searchsorted(groups,ids)
        counts = np.bincount(j,minlength=n)
        sums = np.zeros((n,len(KEYS)))
        np.add.at(sums,j,values)
        denom = weights@counts
        assert denom.min()>0
        by_split.append((weights@sums)/denom[:,None])
    ap = np.mean(by_split,axis=0)
    print("AP means",dict(zip(KEYS,ap[0].round(6),strict=True)))
    v = {k:ap[:,i] for i,k in enumerate(KEYS)}
    diffs = np.stack([v[k]-v[t] for k,t in MAIN],axis=1)
    center,leave,sampled = diffs[0],diffs[1:n+1],diffs[n+1:]
    sd = sampled.std(0,ddof=1)
    assert sd.min()>0
    radius = np.quantile(np.max(abs((sampled-center)/sd),axis=1),.95)
    print("joint multiplier",radius)
    table = io.StringIO()
    w = csv.writer(table,lineterminator="\n")
    w.writerow(["method","reference","AP_difference","low","high","joint_low","joint_high","min_leave_one","max_leave_one"])
    for i,(k,t) in enumerate(MAIN):
        row = [center[i],*np.quantile(sampled[:,i],[.025,.975]),center[i]-radius*sd[i],center[i]+radius*sd[i],
               leave[:,i].min(),leave[:,i].max()]
        print(k,t,"AP and intervals",np.round(row,6))
        w.writerow([k,t,*[f"{val:.8f}" for val in row]])
    # Two orders of replacing the lexical and non-lexical paths at the native product.
    a,b,c,d = [v[k] for k in ("product","local_text","raw_geometry","filters")]
    lexical = .5*((b-a)+(d-c))
    other = .5*((c-a)+(d-b))
    np.testing.assert_allclose(lexical+other,d-a,atol=1e-10)
    for key,x in (("lexical",lexical),("geometry",other),("interaction",d-c-b+a),("product over b1",a-v["b1"])):
        print(key,x[0],np.quantile(x[n+1:],[.025,.975]))
    return table.getvalue()


if __name__=="__main__":
    partial = "--sketchy" in sys.argv
    table = inference([check(s) for s in (SPLITS[:2] if partial else SPLITS)])
    if not partial:
        path = DIR.parent/"contrasts.csv"
        if "--write" in sys.argv:
            path.write_bytes(table.encode())
        assert path.read_bytes()==table.encode()
