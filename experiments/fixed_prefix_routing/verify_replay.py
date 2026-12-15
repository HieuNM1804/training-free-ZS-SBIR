"""Validate the explicit-prompt replays and show paired changes for all endpoints."""

import csv
import io
import sys

import numpy as np

from experiments.fixed_prefix_routing.verify import DIR, ROOT, plan, read, sha
from experiments.conditional_name_residual.verify import DIR as PRIOR, SPLITS, effect
from experiments.static_patch_read.verify import CANONICAL


COMMIT = "5eec39ea36cbb8d9746046b250dbd89fa3054ca4"
LOCK = DIR/"prompt-lock.json"
KEYS = ("bank_b1","explicit_b1","explicit_filters","explicit_conditional")
PAIRS = (("explicit_b1","bank_b1"),("explicit_filters","bank_filters"),
         ("explicit_conditional","bank_conditional"),("explicit_conditional","explicit_b1"),
         ("explicit_conditional","bank_b1"),("explicit_filters","explicit_b1"),
         ("explicit_conditional","explicit_filters"))
METRICS = ("AP","P","miss_rate")


def check(split):
    files = (DIR/f"explicit-{split}.npz",PRIOR/f"pixel-{split}.npz",CANONICAL/f"strict-{split}.npz")
    m,o,r = (read(f.with_suffix(".json")) for f in files)
    for f,meta in zip(files,(m,o,r),strict=True):
        assert sha(f)==meta["npz_sha256"] and meta["coverage"]==m["coverage"] and meta["split"]==split
    assert m["text"]==sha(DIR/"text.json")
    assert m["plan"]==plan("replay.py") and m["commit"]==COMMIT
    assert m["branch"]=="research/fixed-prefix-routing"
    for k in ("queries","photos","classes","bank","anchors","seed","device"):
        assert m[k]==o[k]
    for k,h in m["sources"].items():
        assert h==(o["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    assert m["sources"].keys() >= {"experiments/fixed_prefix_routing/replay.py","tf_sbir/metrics.py",
        "tf_sbir/explicit_prompt_geometry.py","tf_sbir/conditional_name_retrieval.py",
        "docs/results/beta30-text-baseline-v1/reference_query.py"}
    assert max(m["errors"]["operators"])<1e-5 and m["errors"]["query"]<1e-5
    assert max(m["errors"][key] for key in ("sketch","photo"))<5e-4
    if split=="tuberlin":
        assert m["lock"]==sha(LOCK)
        config = read(LOCK)
        for k in ("commit","sources","plan","text"):
            assert config[k]==m[k]
        assert config["reports"]=={f"explicit-{s}.json":sha(DIR/f"explicit-{s}.json") for s in SPLITS[:2]}
    else:
        assert m["lock"] is None
    with np.load(files[0]) as a,np.load(files[1]) as b,np.load(files[2]) as c:
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],c[k])
        labels = a["class_id"]
        assert m["queries"]==len(labels) and len(m["classes"])==len(np.unique(labels))
        if split!="tuberlin":
            np.testing.assert_array_equal(a["source_id"],b["source_id"])
        np.testing.assert_array_equal(a["bank_b1"],c["B1-601"])
        v = {k:a[k].astype(float) for k in KEYS}
        v.update(bank_filters=b["original"].astype(float),bank_conditional=b["outside"].astype(float))
        for k,x in v.items():
            r = m["results"][k] if k in KEYS else o["results"]["original" if k=="bank_filters" else "outside"]
            np.testing.assert_allclose(100*x[:,:2].mean(0),r["ap_p"],atol=1e-8)
            assert (x[:,1]==0).sum()==r["misses"]
            assert len(x)==len(labels) and np.isfinite(x).all()
            if x.shape[1]>2:
                assert (x[:,-2]<11).sum()==r["source"] and (x[:,-3]<11).sum()==r["within"]
                if k in KEYS:
                    np.testing.assert_allclose(x[:,5].mean(),r["win"])
            print(split,k,np.round(r["ap_p"],6),r["misses"],r.get("source",""),
                  np.round(x[:,5].mean()*100,5) if x.shape[1]>2 else "")
        def columns(x):
            return np.column_stack((x[:,0],x[:,1],x[:,1]==0))
        changes = []
        for new,base in PAIRS:
            delta = columns(v[new])-columns(v[base])
            changes.append(delta)
            print(split,new,base,"AP",effect(delta[:,0],labels),"rescued, lost",
                  (delta[:,2]<0).sum(),(delta[:,2]>0).sum())
        return np.asarray(m["classes"])[labels],np.stack(changes,axis=1)


def aggregate(records):
    # Each overlapping name gets the same class weight on both Sketchy splits.
    # TU is a separate population. The three protocols get equal final weight.
    names = [np.asarray(["tu/"+k for k in x]) if i==2 else x for i,(x,_) in enumerate(records)]
    union = np.unique(np.concatenate(names))
    n = len(union)
    assert n==(72 if len(records)==3 else 42)
    draws = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    weights = np.concatenate((np.ones((1,n)),1-np.eye(n),draws))
    pieces = []
    for label,(_,effects) in zip(names,records,strict=True):
        idx = np.searchsorted(union,label)
        count = np.bincount(idx,minlength=n)
        total = np.zeros((n,len(PAIRS)*len(METRICS)))
        np.add.at(total,idx,effects.reshape(len(label),-1))
        denom = weights@count
        assert denom.min()>0
        pieces.append(((weights@total)/denom[:,None]).reshape(-1,len(PAIRS),len(METRICS))*100)
    v = np.mean(pieces,axis=0)
    table = io.StringIO()
    writer = csv.writer(table,lineterminator="\n")
    writer.writerow(["method","reference","metric","delta","class_ci_low","class_ci_high","leave_one_min","leave_one_max"])
    for j,(a,b) in enumerate(PAIRS):
        for r,metric in enumerate(METRICS):
            y = v[:,j,r]
            output = [y[0],*np.quantile(y[n+1:],[.025,.975]),y[1:n+1].min(),y[1:n+1].max()]
            writer.writerow([a,b,metric,*[f"{x:.8f}" for x in output]])
            if r==0:
                print("average",a,b,np.round(output,6))
    return table.getvalue()


if __name__=="__main__":
    partial = "--sketchy" in sys.argv
    splits = SPLITS[:2] if partial else SPLITS
    text = aggregate([check(s) for s in splits])
    if not partial:
        path = DIR.parent/"paired.csv"
        if "--write" in sys.argv:
            path.write_bytes(text.encode())
        assert path.read_bytes()==text.encode()
