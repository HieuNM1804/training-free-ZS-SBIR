"""Recompute all archived counts, matched-source effects and denominator interactions."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import DIR as OLD, effect


DIR=ROOT/"docs/results/depth-asymmetry-controls/results"


def meta(name,s):
    path=DIR/f"{name}-{s}.json"
    info=read(path)
    assert info["branch"]=="research/depth-asymmetry-controls" and info["seed"]==42
    assert info["device"]=="Tesla T4" and info["label_diagnostic"] and re.fullmatch("[0-9a-f]{40}",info["commit"])
    ref=read(OLD/f"origins-{s}.json")
    for k,v in info["sources"].items():
        assert v==(ref["sources"]["checkpoint"] if k=="checkpoint" else sha(ROOT/k)),k
    assert (info["queries"],info["photos"])==PROTOCOL[s]
    # Use the capture bound for the independent block-8 replay, and check
    # the induced top-ten decisions against the archived profiles below.
    assert max(info["errors"])<1e-4
    for k in ("queries","photos","classes","coverage"):
        assert info[k]==ref[k]
    if name=="denominator":
        assert info["reference"]==sha(DIR/f"controls-{s}.json")
    assert info["npz_sha256"]==sha(path.with_suffix(".npz"))
    return info


def validate(info,a,old):
    for k in ("query_index","class_id","source_id"):
        np.testing.assert_array_equal(a[k],old[k])
    q=a["class_id"]
    for name,res in info["results"].items():
        sums,rank=a[name+"_class"],a[name+"_ranks"]
        assert rank.shape==(len(q),2) and np.isfinite(sums).all()
        assert (rank[:,0]<=rank[:,1]).all() and rank.min()>=1 and rank.max()<=info["photos"]
        assert (rank[:,0]<11).sum()==res["within"] and (rank[:,1]<11).sum()==res["full"]
        np.testing.assert_allclose(sums.sum(0)/len(q),res["means"],atol=1e-8)
        for j in (0,1):
            np.testing.assert_array_equal(np.bincount(q,weights=rank[:,j]),sums[:,4+j])


def summary(s):
    raw=meta("controls",s)
    second=meta("denominator",s)
    with np.load(OLD/f"profile-{s}.npz") as old, np.load(DIR/f"controls-{s}.npz") as a, np.load(
            DIR/f"denominator-{s}.npz") as b:
        validate(raw,a,old)
        validate(second,b,old)
        q=old["class_id"]
        for side,base,previous in [("sketch","forward_joint","drawing8_layer00"),
                                   ("photo","reverse_joint","photo8_layer00")]:
            ranks=a[base+"_ranks"]
            np.testing.assert_array_equal(ranks<11,old[previous+"_ranks"]<11)
            np.testing.assert_array_equal(ranks<11,b[side+"_derived_ranks"]<11)
            rep=second["ledger"][side]
            x,t=b[side+"_observed"],b[side+"_terms"]
            np.testing.assert_allclose(x,t.sum(1),atol=2e-8)
            np.testing.assert_allclose(x.mean(0),rep["margins"],atol=1e-9)
            np.testing.assert_allclose(t.mean(0),rep["parts"],atol=1e-9)
            means=np.array(second["results"][side+"_derived"]["means"])
            np.testing.assert_allclose(x.mean(0),means[:2]-means[1:3],atol=1e-7)
            print(s,side,"parts",np.round(t.mean(0),6),"total",np.round(x.mean(0),6))
            if side=="sketch":
                print("fractions",100*t.mean(0)/x.mean(0))
                v=np.bincount(q,weights=t[:,0,0])
                w=np.bincount(q,weights=x[:,0])
                idx=np.random.default_rng(42).integers(len(v),size=(5000,len(v)))
                print("common CI",np.quantile(100*v[idx].sum(1)/w[idx].sum(1),[.025,.975]))
        full=b["sketch_derived_ranks"][:,1]<11
        for pack,keys in ((a,("forward_cka","forward_distance","forward_site","forward_null","input_isotropic",
                              "input_rgb_std","input_rgb_variance","input_no_position","break_sketch")),
                         (b,("sketch_multiplier","sketch_wrong_patch","sketch_pooled","sketch_centered",
                              "sketch_crossed","sketch_parallel","sketch_orthogonal"))):
            for name in keys:
                hit=pack[name+"_ranks"][:,1]<11
                print(s,name,int(hit.sum()),int((full&hit).sum()),int((full&~hit).sum()),int((hit&~full).sum()),
                      effect(full.astype(float)-hit,q))
        # The multiplier is a one-dimensional map. Compare to a raw contrast
        # control independently of the block-0 descriptor.
        print("multiplier minus std",effect((b["sketch_multiplier_ranks"][:,1]<11).astype(float)-
                                             (a["input_rgb_std_ranks"][:,1]<11),q))


if __name__=="__main__":
    for name in SPLITS[:2]:
        summary(name)
