"""Audit every binary counterfactual and compare word heuristics to the label-based upper bound."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT,PROTOCOL,SPLITS,read,sha
from experiments.relation_origin.verify import effect

DIR=ROOT/"docs/results/single-word-fragility/results"
OLD=ROOT/"docs/results/lexical-rank-decomposition/results"


def metadata(f,s):
    m=read(f)
    old=read(OLD/f"factors-{s}.json")
    assert m["branch"]=="research/single-word-fragility" and m["device"]=="Tesla T4"
    assert m["seed"]==42 and re.fullmatch("[0-9a-f]{40}",m["commit"])
    for k,v in m["sources"].items():
        assert v==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    for k in ("queries","photos","coverage","classes","bank","k"):
        assert m[k]==old[k]
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["label_diagnostic"]
    assert m["npz_sha256"]==sha(f.with_suffix(".npz"))
    return m


def counts(s,a,b,earlier,m,name):
    r=m["results"][name]
    q=a["class_id"]
    k=m["k"]
    scores=a[name+"_counts"]
    cases=a[name+"_word"]
    effect_at=a[name+"_effect"]
    outcome=np.unpackbits(a[name+"_bits"],axis=1,count=601).astype(bool)
    weighted=a[name+"_weighted"]
    assert len(q)==scores.shape[0]==outcome.shape[0]
    assert (cases>=0).all() and (cases<601).all()
    pre=scores[:,0]>=k
    rescued=outcome.any(1)&pre
    broken=(~outcome).any(1)&~pre
    np.testing.assert_array_equal(pre,b[name+"_ranks"][:,7,0]>=k)
    np.testing.assert_array_equal(scores[:,5],outcome.sum(1))
    np.testing.assert_array_equal(outcome.any(1),scores[:,1]<k)
    np.testing.assert_array_equal((~outcome).any(1),scores[:,2]>=k)
    np.testing.assert_array_equal(np.take_along_axis(outcome,cases,1),effect_at<k)
    np.testing.assert_array_equal(np.take_along_axis(outcome,scores[:,3:5],1),scores[:,1:3]<k)
    assert (weighted>=-1e-10).all() and (weighted<=1+1e-10).all()
    np.testing.assert_allclose(weighted[outcome.all(1)],1.,atol=1e-10)
    np.testing.assert_allclose(weighted[~outcome.any(1)],0.,atol=1e-10)
    np.testing.assert_allclose(weighted[pre].sum(),r["expected_rescues"])
    np.testing.assert_allclose((1-weighted[~pre]).sum(),r["expected_losses"])
    assert pre.sum()==r["misses"] and rescued.sum()==r["rescuable"] and broken.sum()==r["vulnerable"]
    fixed=earlier[name+"_attr"]
    np.testing.assert_array_equal(cases[:,0],fixed[:,7])
    np.testing.assert_array_equal(cases[:,1],fixed[:,5])
    np.testing.assert_array_equal(cases[:,3],fixed[:,6])
    is_new=pre&(b[name+"_ranks"][:,0,0]<k)
    print(s,name,"missed",pre.sum(),"rescuable",rescued.sum(),"vulnerable",broken.sum(),
          "only one word to rescue",int((pre&(scores[:,5]==1)).sum()),
          "new",is_new.sum(),"new rescuable",(is_new&rescued).sum())
    print("rescue rate",effect(rescued[pre],q[pre]),"loss rate",effect(broken[~pre],q[~pre]))
    print("expected uniform",outcome[pre].sum()/601,(~outcome[~pre]).sum()/601,
          "weighted",r["expected_rescues"],r["expected_losses"])
    for j,tag in enumerate(m["cases"]):
        after=effect_at[:,j]>=k
        assert (pre&~after).sum()==r["recovered"][j] and (~pre&after).sum()==r["broken"][j]
        print(tag,(pre&~after).sum(),(~pre&after).sum(),effect(pre.astype(float)-after,q))
    # Repeated-source reports measure diagnostics after completing every deletion.
    # Other drawings never inform the predictor.
    common=rescued&(scores[:,5]==1)
    ids=a["source_id"]
    first=outcome.argmax(1)
    groups=common&pre
    if groups.any():
        same=np.bincount(ids)
        select=groups&(same[ids]>1)
        print("same-word common rescues",select.sum())
        i=np.where(select)[0]
        copies=(ids[i,None]==ids[None])&(i[:,None]!=np.arange(len(q))[None])
        change=(pre[:,None].astype(np.int8)-(~outcome).astype(np.int8))[:,first[i]].T
        assert change.shape==copies.shape
        for label,mask in (("sibling",copies),("category",(q[i,None]==q[None])&(ids[i,None]!=ids[None]))):
            denom=mask.sum(1)
            good=((change==1)&mask).sum(1)/denom
            bad=((change==-1)&mask).sum(1)/denom
            print(label,np.round(100*np.array([good.mean(),bad.mean()]),4),effect(good-bad,q[i]))


def audit(s):
    f=DIR/f"deletions-{s}.json"
    m=metadata(f,s)
    assert m["words"]==601 and m["b1_error"]<2e-6 and m["replay"]<1e-4
    with np.load(f.with_suffix(".npz")) as a,np.load(OLD/f"factors-{s}.npz") as b,np.load(
            OLD/f"redraw-{s}.npz") as c:
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],c[k])
        for name in ("plain","local"):
            counts(s,a,b,c,m,name)


if __name__=="__main__":
    for s in SPLITS[:2]:
        audit(s)
