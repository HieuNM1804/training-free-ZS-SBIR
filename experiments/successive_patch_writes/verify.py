"""Verify the factorial intervention on every original image before interpreting role contrasts."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.word_role_trajectory.verify import bracket, differences, DIR as OLD

DIR = ROOT/"docs/results/successive-patch-writes/results"


def archive(s):
    file = DIR/f"writes-{s}.json"
    m = read(file)
    info = read(OLD/f"trajectory-{s}.json")
    assert (m["queries"], m["photos"]) == PROTOCOL[s]
    assert m["seed"] == 42 and m["device"] == "Tesla T4" and m["diagnostic"]
    assert m["branch"] == "research/successive-patch-writes" and m["peak"] < 1e-4
    assert m["modes"] == ["silent", "uniform", "observed"] and m["words"] == 601
    assert re.fullmatch("[0-9a-f]{40}",m["commit"]) and re.fullmatch("[0-9a-f]{64}",m["cache_sha256"])
    assert m["original"] == sha(OLD/f"trajectory-{s}.npz")
    assert m["npz_sha256"] == sha(file.with_suffix(".npz"))
    for k, h in m["sources"].items():
        assert h == (info["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert m["coverage"] == info["coverage"] and m["classes"] == info["classes"]
    return file, m


def check(s, detail=True):
    file, m = archive(s)
    with np.load(file.with_suffix(".npz")) as a, np.load(OLD/f"trajectory-{s}.npz") as prev, np.load(
            OLD/f"controls-{s}.npz") as b:
        for name in ("plain","local"):
            word, need, odds = [prev[name+"_"+k] for k in ("word","needed","evidence")]
            n = a[name+"_size"]
            np.testing.assert_array_equal(n, b[name+"_size"])
            ok = n[:,1]>0
            for prompt in m["prompts"]:
                key = name+"_"+prompt
                x = a[key]
                assert x.shape == (len(n),6,3,3) and np.isfinite(x).all()
                err = abs(x[:,:,2,2]-b[key].sum(2)).max()
                assert err < .003, err
                for role in (False, True):
                    ids = bracket(word[ok],need[ok],odds[ok,0],role)
                    groups = word[ok][ids[0]]
                    d = differences(x[ok].reshape(ok.sum(),-1),ids,role).reshape(-1,6,3,3)
                    drawing, photo = d[:,2], d[:,4]
                    gap = photo - drawing
                    print(s, name, prompt, "necessary" if role else "harmful", "peak", float(err))
                    print("draw", np.round(drawing.mean(0).ravel(),3))
                    print("photo",np.round(photo.mean(0).ravel(),3))
                    print("gap",np.round(gap.mean(0).ravel(),3))
                    if not detail:
                        continue
                    for tag,z in (("delta",gap),("draw",drawing),("photo",photo)):
                        for i, mode in ((0,"silent"),(1,"uniform")):
                            joint = z[:,2,2]-z[:,i,2]-z[:,2,i]+z[:,i,i]
                            first = z[:,2,2]-z[:,i,2]
                            last = z[:,2,2]-z[:,2,i]
                            print(tag, mode, "11", effect(first,groups,1), "12",effect(last,groups,1),
                                  "interaction",effect(joint,groups,1))
                    h = d[:,:,2,0] + d[:,:,0,2] - d[:,:,0,0] - d[:,:,2,2]
                    print("H by site", np.round(h.mean(0),5), "photo minus sketch", effect(h[:,4]-h[:,2],groups,1))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
