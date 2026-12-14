"""Audit late-query attention factors and allocate per-query AP changes over all six orders."""

import re
from itertools import permutations

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.conditional_patch_response.verify import DIR as OLD

DIR = ROOT/"docs/results/last-query-geometry/results"


def increments(values):
    total = np.zeros((len(values[0,0,0]),3))
    for order in permutations(range(3)):
        state = [0,0,0]
        for k in order:
            before = values[tuple(state)]
            state[k]=1
            total[:,k] += (values[tuple(state)]-before)/6
    np.testing.assert_allclose(total.sum(1),values[1,1,1]-values[0,0,0],atol=1e-12)
    return total


def report_stats(z,classes,m):
    assert z.shape==(len(classes),14) and np.isfinite(z).all()
    assert (z[:,:2]>=0).all() and (z[:,:2]<=1.00001).all()
    assert (z[:,2:6]>=0).all() and (z[:,4:6]<=np.log(49)+1e-5).all()
    assert (z[:,6]>=0).all() and (z[:,6]<=1).all() and (abs(z[:,7])<=1.00001).all()
    assert (z[:,8:10]>=0).all() and (abs(z[:,12:])<=1.00001).all()
    z = z.astype(float)
    print("means",np.round(z.mean(0),5),"angle fraction",round(z[:,9].mean()/z[:,8:10].mean(0).sum(),6))
    for j in (0,2,4,10,12):
        print(m["stats"][j], "off - on", effect(z[:,j+1]-z[:,j],classes,1))


def check(s):
    path = DIR/f"geometry-{s}.json"
    m = read(path)
    ref = read(OLD/f"pilot-{s}.json")
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["npz_sha256"]==sha(path.with_suffix(".npz"))
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["anchors"]==4096
    assert re.fullmatch("[0-9a-f]{40}",m["commit"]) and m["branch"]=="research/last-query-geometry"
    assert max(m["errors"])<1e-4
    for k,v in m["sources"].items():
        assert v==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    for k in ("pilot","classes","coverage","split","columns","bank"):
        assert m[k]==ref[k]
    with np.load(path.with_suffix(".npz")) as a, np.load(OLD/f"pilot-{s}.npz") as b:
        ids = a["query_index"]
        q = a["class_id"][ids]
        for k in ("class_id","source_id"):
            np.testing.assert_array_equal(a[k][ids],b[k])
        np.testing.assert_array_equal(ids,b["query_index"])
        np.testing.assert_array_equal(a["gallery_class"][a["source_id"]],a["class_id"])
        assert len(ids)==m["pilot"] and (np.bincount(q)==32).all()
        print(s,"sketches")
        report_stats(a["sketch"],a["class_id"],m)
        print(s,"photos")
        report_stats(a["photo"],a["gallery_class"],m)
        diff = a["m0_s0_r0"][:,:2]-b["visual_observed"][:,:2]
        print("pilot observed AP P mean change",100*diff.mean(0,dtype=float))
        values = {}
        for idx in np.ndindex(2,2,2):
            key = "m%d_s%d_r%d"%idx
            y = a[key]
            assert y.shape==(len(ids),9) and np.isfinite(y).all()
            val = m["results"][key]
            np.testing.assert_allclose(100*y[:,:2].mean(0,dtype=float),val["ap_p"])
            assert (y[:,1]==0).sum()==val["misses"] and (y[:,-2]<11).sum()==val["source"]
            print(key,np.round(val["ap_p"],4),val["misses"],val["source"])
            values[idx] = y[:,0].astype(float)
        parts = increments(values)
        for i,tag in enumerate(("mass","scale","direction")):
            print("contribution",tag,effect(parts[:,i],q))
        print("total",effect(parts.sum(1),q))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
