"""Audit the signed decomposition and correlations of fixed class profiles, after scoring."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.successive_patch_writes.verify import archive, OLD, bracket, differences

DIR = ROOT/"docs/results/patch-write-compensation/results"


def verify(s, detail=True):
    base, prior = archive(s)
    path = DIR/f"compensation-{s}.json"
    info = read(path)
    assert info["previous"] == sha(base.with_suffix(".npz"))
    for k in ("coverage", "classes", "queries", "photos", "prompts", "sites", "device", "seed", "split"):
        assert info[k] == prior[k]
    assert info["branch"] == "research/patch-write-compensation" and info["diagnostic"]
    assert re.fullmatch("[0-9a-f]{40}",info["commit"])
    for k, val in info["sources"].items():
        assert val == (prior["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    assert sha(path.with_suffix(".npz")) == info["npz_sha256"]
    assert max(info["errors"]) < 1e-4 and max(info["errors"][::2]) < 1e-12
    assert info["parts"] == ["attention","mlp","layernorm","l2","total","native","early","late","base"]
    with np.load(path.with_suffix(".npz")) as a, np.load(base.with_suffix(".npz")) as b, np.load(
            OLD/f"trajectory-{s}.npz") as events:
        for prompt in info["prompts"]:
            table = a[prompt+"_class"]
            assert table.shape==(len(info["classes"]),3,9,9)
            np.testing.assert_allclose(table[:,:,:4].sum(2), table[:,:,4],atol=2e-6)
            np.testing.assert_allclose(table[:,:,:,6:].sum(3) - table[:,:,:,4],table[:,:,:,5],atol=2e-6)
            cross, sketch, photo = table.mean(0)
            for m in (sketch,photo):
                assert np.linalg.eigvalsh(m).min() > -1e-10
            norm = np.sqrt(np.outer(sketch.diagonal(),photo.diagonal()))
            cc = cross/norm
            assert (np.abs(cc) <= 1 + 1e-8).all()
            print(s,prompt,"across class", np.round(cross.diagonal(),4))
            print("correlation",np.round(cc.diagonal(),4))
            print("sketch to photo(native)",np.round(cc[:,5],4))
            print("native sketch to photo",np.round(cc[5],4))
            print("component alignments",np.round(cross[:,5]/cross[5,5],4),
                  np.round(cross[5]/cross[5,5],4))
            for name in ("plain","local"):
                key = name+"_"+prompt
                sizes = a[name+"_size"]
                np.testing.assert_array_equal(sizes,b[name+"_size"])
                x = a[key]
                writes = b[key]
                assert x.shape == (len(sizes),6,9) and np.isfinite(x).all()
                np.testing.assert_allclose(x[:,:,:4].sum(-1),x[:,:,4],atol=1e-5)
                np.testing.assert_allclose(x[:,:,6:].sum(-1)-x[:,:,4],x[:,:,5],atol=1e-5)
                np.testing.assert_allclose(x[:,:,5],writes[:,:,2,2],atol=.0001)
                true = writes[:,:,2,0]+writes[:,:,0,2]-writes[:,:,0,0]-writes[:,:,2,2]
                np.testing.assert_allclose(x[:,:,4],true,atol=.0002)
                ok = sizes[:,1]>0
                w, need, z = (events[name+"_"+k][ok] for k in ("word","needed","evidence"))
                for role in (False,True):
                    ids = bracket(w,need,z[:,0],role)
                    groups = w[ids[0]]
                    d = differences(x[ok].reshape(len(w),-1),ids,role).reshape(-1,6,9)
                    gap = d[:,4]-d[:,2]
                    print(name,role, "gap",np.round(gap.mean(0),4))
                    if detail:
                        print("sketch, photo",np.round(d[:,2].mean(0),4),np.round(d[:,4].mean(0),4))
                        for tag, v in (("attn",gap[:,0]),("mlp",gap[:,1]),("ln",gap[:,2]),("l2",gap[:,3]),
                                       ("denominators",gap[:,2:4].sum(1)),("all",gap[:,4])):
                            print(tag, effect(v,groups,1))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        verify(split)
