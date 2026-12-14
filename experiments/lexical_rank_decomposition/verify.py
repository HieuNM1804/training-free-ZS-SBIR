"""Verify exact word factors and compare repeated failures without pooling any retrieval queries."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha,paired

DIR=ROOT/"docs/results/lexical-rank-decomposition/results"
LOCAL=ROOT/"docs/results/local-lexical-agreement/results"
OLD=ROOT/"docs/results/photo-error-coupling/results"
SOURCE=ROOT/"docs/results/paired-domain-geometry/results"


def metadata(file,s):
    m=read(file)
    ref=read(SOURCE/f"geometry-{s}.json")
    assert m["branch"]=="research/lexical-rank-decomposition" and re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["device"]=="Tesla T4" and m["label_diagnostic"] and m["seed"]==42
    assert m["replay"]<1e-4 and m["b1_error"]<2e-6
    for k in ("coverage","classes","queries","photos","bank"):
        assert m[k]==ref[k]
    for k,v in m["sources"].items():
        assert v==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    assert m["npz_sha256"]==sha(file.with_suffix(".npz"))
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["k"]==(100 if s=="sketchy_1" else 200)
    return m


def lookup(x,label):
    y=paired(100*x.astype(float),label)
    return np.round([y["mean"],*y["class_ci"]],4)


def check_counts(ids,attr,labels,source,n):
    # Recompute exact proportions from the independently chosen identifiers.
    for i in np.linspace(0,len(labels)-1,min(100,len(labels)),dtype=int):
        conditions=[(source==source[i])&(np.arange(len(source))!=i),
                    (labels==labels[i])&(source!=source[i]),labels!=labels[i]]
        for j,s in enumerate(conditions):
            if not s.any():
                continue
            base,miss,new,category,bad,wrong,right,guess,_=ids[s].T
            target=np.column_stack([new,miss,category==ids[i,3],bad==ids[i,4],wrong==ids[i,5],right==ids[i,6],
                guess==ids[i,7],new*(category==ids[i,3]),new*(wrong==ids[i,5]),new*(bad==ids[i,4]),base]).mean(0)
            np.testing.assert_allclose(attr[i,j,[0,1,2,3,4,5,6,9,10,11,13]],target,atol=1e-8)


def audit(s):
    f=DIR/f"factors-{s}.json"
    h=DIR/f"redraw-{s}.json"
    m,r=metadata(f,s),metadata(h,s)
    assert r["reference"]==sha(f)
    k=m["k"]
    with np.load(f.with_suffix(".npz")) as a,np.load(h.with_suffix(".npz")) as b,np.load(
        LOCAL/f"comparison-{s}.npz") as old,np.load(OLD/f"coupling-{s}.npz") as prior,np.load(
        SOURCE/f"geometry-{s}.npz") as source:
        for key in ("query_index","class_id"):
            for file in (b,old,prior,source):
                np.testing.assert_array_equal(a[key],file[key])
        q=a["class_id"]
        g=a["gallery_class"]
        src=b["source_id"]
        np.testing.assert_array_equal(src,source["source_id"])
        np.testing.assert_array_equal(g[src],q)
        count=np.bincount(src)[src]
        size=np.bincount(q)[q]
        np.testing.assert_array_equal(b["counts"],np.stack((count-1,size-count,len(q)-size),1))
        for name,key in (("plain","raw-word-times-B1"),("local","agree_first_before")):
            x=a[name+"_ranks"]
            obs=a[name+"_target"]
            d=a[name+"_fixed"]
            m0=m["results"][name]
            assert max(m0["check"])<1e-7 and m0["query_zeros"]==m0["photo_zeros"]==0
            assert np.isfinite(d).all() and (d[:,:,-1]==1).all()
            assert (q[:,None]==g[x[:,:,2]]).all() and (q[:,None]!=g[x[:,:,3]]).all() and (q[:,None]!=g[x[:,:,4]]).all()
            assert x.shape==(len(q),8,5)
            fail=x[:,:,0]>=k
            np.testing.assert_array_equal(fail.sum(0),m0["missed"])
            np.testing.assert_allclose(x[:,:,1].mean(0),m0["hits"])
            np.testing.assert_array_equal(fail[:,7],obs[:,0]>=k)
            np.testing.assert_array_equal(fail[:,7],prior[name][:,0]>=k)
            np.testing.assert_array_equal(fail[:,7],old[key][:,1]==0)
            if name=="plain":
                np.testing.assert_array_equal(fail[:,0],old["B1-601"][:,1]==0)
            np.testing.assert_array_equal(d[:,0,0]<0,fail[:,0])
            np.testing.assert_array_equal(d[:,1,:4].sum(1)<0,fail[:,7])
            new=fail[:,7]&~fail[:,0]
            recovered=fail[:,0]&~fail[:,7]
            print(s,name,"masks",fail.sum(0),"new",int(new.sum()),"recovered",int(recovered.sum()),
                  "with J removed",int((new&~fail[:,3]).sum()),"fixed",int((new&(d[:,1,:3].sum(1)>0)).sum()),
                  "strict count differences vs previous",int((prior[name][:,0]!=obs[:,0]).sum()))
            print("fixed",np.round(d[new,1,:4].mean(0),4),"hits",np.round(x[:,:,1].mean(0),3))
            ids=b[name+"_attr"]
            attr=b[name+"_average"]
            np.testing.assert_array_equal(ids[:,:3],np.column_stack([fail[:,0],fail[:,7],new]))
            np.testing.assert_array_equal(ids[:,3],g[x[:,7,4]])
            np.testing.assert_array_equal(ids[:,4],x[:,7,4])
            np.testing.assert_array_equal(ids[:,8],x[:,7,2])
            assert (ids[:,5:8]>=0).all() and (ids[:,5:8]<601).all()
            check_counts(ids,attr,q,src,len(q))
            ok=new&(count>1)
            ref=r["results"][name]
            assert ok.sum()==ref["eligible"]
            np.testing.assert_allclose(attr[ok].mean(0),ref["means"],atol=1e-8)
            for j in (0,1,2,3,4,7,8,9,10,12):
                print(r["columns"][j],np.round(attr[ok,:,j].mean(0)*100,3),
                      lookup(attr[ok,0,j]-attr[ok,1,j],q[ok]))


if __name__=="__main__":
    for split in SPLITS[:2]:
        audit(split)
