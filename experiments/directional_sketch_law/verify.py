"""Verify convergence of the density and agreement of the score with the scalar relation."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR=ROOT/"docs/results/directional-sketch-law/results"
BASE=ROOT/"docs/results/depth-asymmetry-controls/results"


def meta(mode,s):
    f=DIR/f"{mode}-{s}.json"
    x=read(f)
    previous=read(BASE/f"denominator-{s}.json")
    assert x["device"]=="Tesla T4" and x["seed"]==42 and x["branch"]=="research/directional-sketch-law"
    assert x["label_diagnostic"] and (x["queries"],x["photos"])==PROTOCOL[s]
    assert re.fullmatch("[0-9a-f]{40}",x["commit"])
    for key,val in x["sources"].items():
        assert val==(previous["sources"]["checkpoint"] if key=="checkpoint" else sha(ROOT/key)),key
    assert x["coverage"]==previous["coverage"] and x["classes"]==previous["classes"]
    assert x["npz_sha256"]==sha(f.with_suffix(".npz"))
    if mode=="high":
        assert x["reference"]==sha(DIR/f"law-{s}.json") and x["nodes"]==64
    else:
        assert x["nodes"]==16
        assert max(z["eigen"] for z in x["checks"].values())<1e-9
        assert max(z["replay"] for z in x["checks"].values())<1e-4
    return x


def audit(split):
    initial=meta("law",split)
    final=meta("high",split)
    with np.load(DIR/f"law-{split}.npz") as a,np.load(DIR/f"high-{split}.npz") as b,np.load(
            BASE/f"denominator-{split}.npz") as old:
        for k in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],old[k])
        labels=a["class_id"]
        ref=a["residual_score"]
        for x in (old["sketch_multiplier_ranks"],a["cosine"][:,4:6]):
            np.testing.assert_array_equal(x<11,ref[:,4:6]<11)
        for info,pack in ((initial,a),(final,b)):
            for key,r in info["results"].items():
                z=pack[key]
                assert z.shape==(len(labels),7) and np.isfinite(z).all()
                assert (z[:,5]<11).sum()==r["full"] and (z[:,4]<11).sum()==r["within"]
                np.testing.assert_allclose(z.mean(0,dtype=float),r["means"],atol=1e-8)
                if info is final:
                    coarse=b[key+"_coarse"]
                    flips=((coarse[:,1]<11)!=(z[:,5]<11)).sum()
                    assert flips==r["flips"]==0
                    assert r["audit128"]<1e-4 and r["mean_change"]<1e-5
                    changes=((a[key+"_integrated"][:,5]<11)!=(z[:,5]<11)).sum()
                    print("refine",split,key,r["full"],"changes",changes,"vs score",
                          effect((z[:,5]<11).astype(float)-(ref[:,5]<11),labels))
                else:
                    print("initial",split,key,r["full"],r["within"])
        return final["results"]["residual"]["full"]>initial["results"]["residual_score"]["full"]


if __name__=="__main__":
    flags=[audit(s) for s in SPLITS[:2]]
    print("Advance",all(flags))
