"""Reconstruct the expected per-query increments for every order of four existing factors."""

from itertools import permutations

import numpy as np

from experiments.reference_free_read.verify import DIR as CLEAN
from experiments.static_patch_read.verify import DIR as OLD,ROOT,SPLITS,read,sha,effect,summary

DIR = ROOT/"docs/results/static-score-attribution/results"


def all_orders(values):
    components = np.zeros((len(values[0,0,0,0]),4))
    for order in permutations(range(4)):
        state = [0]*4
        for i in order:
            before = values[tuple(state)]
            state[i] = 1
            components[:,i] += (values[tuple(state)]-before)/24
    np.testing.assert_allclose(components.sum(1),values[1,1,1,1]-values[0,0,0,0],atol=1e-12)
    return components


def check(s):
    path = DIR/f"score-{s}.json"
    m,old = read(path),read(OLD/f"full-{s}.json")
    assert m["commit"]=="87ec6b352d6104e92593d3a41ac4c5e408d53a22" and m["seed"]==42
    assert m["device"]=="Tesla T4" and m["branch"]=="research/static-score-attribution"
    assert m["npz_sha256"]==sha(path.with_suffix(".npz")) and max(m["peak"],m["replay"],m["b1_error"])<1e-4
    assert m["order"]==["lexical","text","visual","covariance"]
    for k in ("split","classes","coverage","queries","photos","columns","bank","anchors"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path.with_suffix(".npz")) as a,np.load(OLD/f"full-{s}.npz") as b,np.load(
            CLEAN/f"clean-{s}.npz") as c:
        ids,q = a["query_index"],a["class_id"]
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k][b["pilot"]])
            np.testing.assert_array_equal(a[k],c[k][ids])
        for k,ref in (("0000",c["static_joint"]),("1111",b["combined_static"])):
            difference = a["score_"+k][:,:2]-ref[ids,:2]
            assert abs(difference).max()<1e-4 and abs(difference).mean(0,dtype=float).max()<2e-6
        x = {}
        for idx in np.ndindex(2,2,2,2):
            k = "score_%d%d%d%d"%idx
            y = x[idx] = a[k].astype(float)
            assert len(y)==len(q)
            summary(y,m["results"][k])
        for metric,fun in (("AP",lambda z:z[:,0]),("source",lambda z:(z[:,-2]<11).astype(float)),
                           ("hit",lambda z:(z[:,1]>0).astype(float))):
            values = {k:fun(v) for k,v in x.items()}
            parts = all_orders(values)
            for i,k in enumerate(m["order"]):
                print(s,metric,k,effect(parts[:,i],q))
            print(s,metric,"total",effect(parts.sum(1),q))
        for i,k in enumerate(m["order"]):
            no_i = tuple(int(i!=j) for j in range(4))
            print(s,k,"last",effect(x[1,1,1,1][:,0]-x[no_i][:,0],q))
        return m


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
