"""Replay all archived metrics and attribute both lexical contrasts without GPU data."""

from itertools import permutations
import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


DIR=ROOT/"docs/results/word-layout-evidence/results"
BASE=ROOT/"docs/results/patch-input-domain/results"


def metadata(path):
    z=read(path)
    assert z["branch"]=="research/word-layout-evidence" and z["seed"]==42
    assert z["device"]=="Tesla T4" and re.fullmatch("[0-9a-f]{40}",z["commit"])
    for k,v in z["sources"].items():
        if k=="checkpoint":
            assert v==read(BASE/"capture-0.json")["sources"][k]
        else:
            assert sha(ROOT/k)==v,k
    if "split" in z:
        s=z["split"]
        original=read(BASE/f"pilot-{s}.json")
        assert (z["total"],z["photos"])==PROTOCOL[s]
        assert z["queries"]==32*len(z["classes"]) and z["replay"]<1e-4 and z["b1_error"]<2e-6
        for k in ("classes","queries","photos","bank","coverage"):
            assert z[k]==original[k]
        assert z["npz_sha256"]==sha(path.with_suffix(".npz"))
    return z


def ratio(num,den,labels):
    weights=np.bincount(labels,weights=num)
    totals=np.bincount(labels,weights=den)
    draws=np.random.default_rng(42).integers(len(weights),size=(5000,len(weights)))
    boot=weights[draws].sum(1)/totals[draws].sum(1)
    return np.round(100*np.r_[num.sum()/den.sum(),np.quantile(boot,[.025,.975])],4)


def check(split):
    path=DIR/f"pilot-{split}.json"
    f=DIR/f"shapley-{split}.json"
    info,meta=metadata(path),metadata(f)
    assert meta["reference"]==sha(path) and meta["label_diagnostic"] and meta["error"]<1e-9
    with np.load(path.with_suffix(".npz")) as a, np.load(f.with_suffix(".npz")) as b, np.load(
            BASE/f"pilot-{split}.npz") as ref, np.load(BASE/f"input-{split}.npz") as all_rows:
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],ref[k])
        for k in ("query_index","all_classes"):
            np.testing.assert_array_equal(b[k],a[k])
        np.testing.assert_array_equal(a["all_classes"],all_rows["class_id"])
        np.testing.assert_array_equal(b["source_id"],all_rows["source_id"])
        np.testing.assert_array_equal(b["gallery_classes"],all_rows["gallery_class"])
        for key,entry in info["results"].items():
            assert a[key].shape==(info["queries"],2)
            assert ((a[key]>=0)&(a[key]<=1)).all()
            assert a[key+"_words"].shape==(info["total"],2)
            np.testing.assert_allclose(100*a[key].mean(0,dtype=float),entry["metrics"],atol=1e-8)
            np.testing.assert_allclose(a[key+"_words"].mean(0),entry["word_margins"],atol=1e-8)
            assert (a[key+"_diag"][:,-2]<11).sum()==entry["source_hits"]
            d=paired(100*(a[key][:,0].astype(float)-a["base"][:,0]),a["class_id"])
            print(split,key,np.round(entry["metrics"],4),np.round([d["mean"],*d["class_ci"]],5))
        table=b["cases"]
        assert table.shape==(info["total"],16,2)
        for code,key in ((0,"base"),(15,info["primary"])):
            np.testing.assert_allclose(table[:,code],a[key+"_words"],atol=1e-7)
            np.testing.assert_allclose(a[key].mean(0,dtype=float),b[f"rank{code}"].mean(0,dtype=float),atol=1e-5)
        # Any sketch radius can only rescale the margins of that query.
        assert b["query_norm"].min()>0 and b["gallery_norm"].min()>0
        np.testing.assert_allclose(table[:,::2]*b["query_norm"][:,None,None],table[:,1::2],atol=1e-9)
        effects=np.zeros_like(b["effects"])
        for order in permutations(range(4)):
            mask=0
            for k in order:
                after=mask+(1<<k)
                effects[:,k]+=(table[:,after]-table[:,mask])/24
                mask=after
        diff=table[:,15]-table[:,0]
        np.testing.assert_allclose(effects,b["effects"],atol=1e-10)
        np.testing.assert_allclose(effects.sum(1),diff,atol=1e-10)
        np.testing.assert_allclose(effects.mean(0),meta["effects"],atol=1e-10)
        for key,r in meta["results"].items():
            np.testing.assert_allclose(100*b["rank"+key].mean(0,dtype=float),r,atol=1e-8)
        print("share of mean increase",100*effects.mean(0)/diff.mean(0))
        print("sketch norm class ratio",ratio(effects[:,0,1],diff[:,1],a["all_classes"]))
        print("relative increase",ratio(diff[:,1],table[:,0,1],a["all_classes"]))
        print("radius-only rank deviations",[(i,j,np.max(np.abs(b[f"rank{i}"]-b[f"rank{j}"]),0))
              for i,j in ((0,1),(14,15))])
    return {k:z["metrics"][0] for k,z in info["results"].items()}


def audit():
    workers=[metadata(DIR/f"capture-{i}.json") for i in (0,1)]
    assert sum(w["rows"] for w in workers)==52089 and max(max(w["max_error"]) for w in workers)<1e-4
    rows=[check(s) for s in SPLITS[:2]]
    mean={k:np.mean([x[k] for x in rows]) for k in rows[0]}
    print("mean AP", {k:round(v,5) for k,v in mean.items()})
    print("Advance",all(mean["directed"]>mean[k] for k in ("base","reverse","wrong_word","misregistered")))


if __name__=="__main__":
    audit()
