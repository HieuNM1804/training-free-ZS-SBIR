"""Post-scoring summaries. Every file read is restricted to Sketchy Ext-1."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.ext1_visual_error_audit.summary import ROOT, DIR, LABELS


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(stem,key="sha256"):
    name = stem if isinstance(stem,Path) else DIR/(stem+".npz")
    m = json.loads(name.with_suffix(".json").read_bytes())
    assert m["split"]=="sketchy_1" and sha(name)==m[key]
    for k,v in m.get("sources",{}).items():
        if key=="sha256":
            assert sha(ROOT/k)==v,k
    with np.load(name) as f:
        return {k:f[k] for k in f.files},m


def cluster(values,labels):
    n = labels.max()+1
    u = np.zeros((n,values.shape[1]))
    np.add.at(u,labels,values)
    w = np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=5000)
    return (w@u)/(w@np.bincount(labels))[:,None]


def ci(draws):
    return np.quantile(draws,[.025,.975],axis=0).T


def report(mode):
    a,m = load(mode)
    base,tag = ("reference-free-read/results/clean","static_visual") if mode=="zero" else (
                "static-patch-read/results/full","visual_static")
    original,r = load(ROOT/f"docs/results/{base}-sketchy_1.npz","npz_sha256")
    assert m["seen"]==r["anchors"] and r["coverage"]["sketch"]["path_sha256"]==m["coverage"]["sketch"]
    assert r["coverage"]["photo"]["path_sha256"]==m["coverage"]["photo"]
    for k in ("query_index","class_id","source_id"):
        np.testing.assert_array_equal(a[k],original[k])
    err = abs(a["ap_p"]-original[tag][:,:2])
    assert err[:,1].max()==0 and err[:,0].mean()<1e-6 and err[:,0].max()<2e-5
    v = a["loss"]
    c,s = a["class_id"],a["source_id"]
    assert v.shape==(14179,25,5) and len(a["photo_class"])==17100
    assert (np.bincount(s)[s]==a["peer_count"]+1).all()
    np.testing.assert_allclose(v[np.arange(len(c)),c],0,atol=1e-11)
    np.testing.assert_allclose(v.sum((1,2)),1-a["ap_p"][:,0],atol=1e-6)
    assert np.isfinite(v).all() and v.min()>-1e-11
    assert (a["peer_count"]==0).sum()==1
    z = v.sum(1)*100
    per = cluster(z,c)
    nonself = z-100*a["source_item"]
    weights = 1/np.bincount(s)[s]
    share = ci(100*per/per.sum(1,keepdims=True))
    print(mode,"max AP/P difference",err.max(0),"AP / P",a["ap_p"].mean(0,dtype=float)*100)
    print("loss by category and share intervals",np.round(np.column_stack([z.mean(0),share]),4))
    print("without source item",nonself.mean(0),"equal source",np.average(z,0,weights=weights))
    print("top100 positive cost",np.round(z.mean(0)-100*a["after100"].mean(0),5))
    print("miss",sum(a["ap_p"][:,1]==0))
    mtx = np.zeros((25,25,5))
    np.add.at(mtx,c,v*100/len(v))
    rows = []
    for i in range(25):
        for j in range(25):
            if i!=j:
                rows.append([m["classes"][i],m["classes"][j],mtx[i,j].sum(),*mtx[i,j]])
    rows.sort(key=lambda x:-x[2])
    print("largest pairs",[(x,y,round(d,3)) for x,y,d,*_ in rows[:8]])
    print("largest by stratum",[[tuple(row[:2])+ (round(row[3+t],3),)
           for row in sorted(rows,key=lambda x:-x[3+t])[:3]] for t in [2,1,0]])
    print("top class frequency",np.bincount(mtx.sum(1).argmax(1),minlength=5))
    f = DIR.parent/f"{mode}-pairs.csv"
    with f.open("w",encoding="utf8",newline="") as fo:
        writer = csv.writer(fo,lineterminator="\n")
        writer.writerow(["query_class","wrong_photo_class","loss_points",*LABELS])
        for x,y,*row in rows:
            writer.writerow([x,y,*[f"{d:.9f}" for d in row]])
    return a,m


def spatial(a,ref):
    z,m = load("spatial")
    assert sha(ROOT/"experiments/ext1_visual_error_audit/spatial.py")==m["code"]
    assert m["inputs"]==ref["tensors"]
    c = a["class_id"]
    s = a["source_id"]
    np.testing.assert_array_equal(s,z["source_id"])
    np.testing.assert_array_equal(c,z["class_id"])
    d = z["comparisons"]
    loss = d[:,-1:]
    np.testing.assert_allclose(loss[:,0],1-a["ap_p"][:,0],atol=1e-6)
    diff = d[:,:10]-d[:,10:20]
    dist = cluster(np.column_stack((diff,loss)),c)
    means = diff.mean(0)/loss.mean()
    uncertainty = ci(dist[:,:10]/dist[:,-1:])
    # Every within-source contrast averages redraws of the same ID, with no fitting.
    _,idx,n = np.unique(s,return_inverse=True,return_counts=True)
    def within(t):
        total = np.zeros((len(n),t.shape[1]))
        np.add.at(total,idx,t)
        return t-total[idx]/n[idx,None]
    x = within(z["features"])
    y = within(np.column_stack([loss,a["loss"].sum(1)[:,[2,1,0]]]))*100
    corr = x.T@y/(np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:])
    print("spatial wrong-right, class-adjusted, CI and within-source correlations")
    for i,name in enumerate(m["features"]):
        print(name,np.round([d[:,i].mean()/loss.mean(),means[i],*uncertainty[i],*corr[i]],5))
    print("same-source extrema, spread and head diagnostics")
    for j in range(len(m["features"])):
        order = np.lexsort((z["features"][:,j],idx))
        starts = np.r_[0,np.cumsum(n)[:-1]]
        low,high = order[starts],order[starts+n-1]
        ok = n>1
        delta = (y[high]-y[low])[ok]
        print(m["features"][j],"high-low",np.round(delta.mean(0),4),np.round(ci(cluster(delta,c[high][ok]))[0],4))


def peers(a):
    panels = []
    for seed in (42,44):
        r,m = load(f"peer-{seed}")
        assert m["code"]==sha(ROOT/"experiments/ext1_visual_error_audit/peers.py")
        np.testing.assert_array_equal(r["seeds"],[seed,seed+1])
        for k in ("class_id","source_id"):
            np.testing.assert_array_equal(r[k],a[k])
        panels.extend(r["loss"])
    u = a["loss"].sum(1)
    take = a["peer_count"]>0
    for x in panels:
        np.testing.assert_allclose(x[take][:,[0,3]].sum(1),u[take][:,[0,3]].sum(1),atol=1e-9)
        np.testing.assert_allclose(x.sum(1),u.sum(1),atol=1e-9)
    alt = np.mean(panels,axis=0)
    delta = (u-alt)[take]*100
    print("other source panels",np.round(np.mean(panels,1)*100,5))
    print("paired-other",np.round(delta.mean(0),5),"ci",np.round(ci(cluster(delta,a["class_id"][take])),4))
    print("redraw repeat excess",delta[:,:2].sum(1).mean(),ci(cluster(delta,a["class_id"][take])[:,:2].sum(1)))


if __name__=="__main__":
    a,m = report("zero")
    report("recorded")
    spatial(a,m)
    if (DIR/"peer-42.npz").exists():
        peers(a)
