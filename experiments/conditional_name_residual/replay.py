"""Independent pixel replay. Transfer requires the original advance criterion and a verified hash."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_name_residual import study
from experiments.static_patch_read import replay as old
from tf_sbir import conditional_name_retrieval as api

data, cache, independent = old.data, old.cache, old.independent
LOCK = data.OUT/"transfer-lock.json"
STRONG = {"sketchy_1": 68.46038020872169, "sketchy_2": 69.88678622285936}
BENCHMARK = {"sketchy_1": "8a7035f59592edeacda951e6d0593fb35c93adddd1c8741c51a6dcbebfbf3d69",
             "sketchy_2": "e0fab3de3ee345d4cccbfc112e6782b009e3401fcc8973a316f042de783abd82"}
EXECUTED = "3115b0fc68a815ed242a7ed458c3cc1074878631"


def sources():
    return {**old.sources(), **study.sources(), **study.original.common.sources(
            Path(__file__), Path(api.__file__), Path(__file__).with_name('full.md'))}


def eligible():
    reports, panels = {}, {}
    for phase in ("pilot", "full"):
        rows = panels[phase] = []
        for split in data.SPLITS:
            f = data.OUT/f"conditional-{phase}-{split}.json"
            m = data.evaluate.read(f)
            assert m["plan"] == study.PLAN and m["sources"] == study.sources()
            assert m["split"] == split and m["phase"] == phase and m["commit"] == EXECUTED
            assert m["npz_sha256"] == data.encode.sha(f.with_suffix(".npz"))
            reports[f.name] = data.encode.sha(f)
            rows.append(m)
    def mean(phase, key, field):
        return np.mean([row["results"][key][field] for row in panels[phase]], axis=0)
    def ap(phase, key):
        return mean(phase, key, "ap_p")[0]
    valid = True
    for phase, rows in panels.items():
        valid &= ap(phase, "outside")>=ap(phase, "original")
        for tag in ("original", "centered", "wrong_plane", "wrong_names")[:4 if phase=="pilot" else 3]:
            valid &= mean(phase, "outside", "win")>mean(phase, tag, "win")
        for m in rows:
            r = m["results"]
            valid &= r["outside"]["ap_p"][0]>75 and r["outside"]["source"]>=r["original"]["source"]
    changes = []
    for m in panels["full"]:
        split = m["split"]
        r = m["results"]
        assert m["panel"]==m["queries"]
        valid &= r["outside"]["ap_p"][0]-STRONG[split]>=5 and r["outside"]["win"]>r["original"]["win"]
        with np.load(data.OUT/f"conditional-pilot-{split}.npz") as pilot, np.load(
                data.OUT/f"conditional-full-{split}.npz") as all_rows:
            mask = ~np.isin(all_rows["source_id"], pilot["source_id"])
            delta = all_rows["outside"].astype(float)-all_rows["original"]
            changes.append(delta[mask][:, [0, 5]].mean(0))
    valid &= (np.mean(changes, axis=0)>0).all()
    valid &= mean("full", "outside", "misses")<=mean("full", "original", "misses")
    valid &= all(ap("full", "outside")>ap("full", k) for k in ("original", "centered", "wrong_plane"))
    return bool(valid), reports


def freeze(commit):
    valid, reports = eligible()
    assert valid and not LOCK.exists()
    data.encode.write_json(LOCK, dict(method="outside", branch=study.BRANCH, commit=commit,
        plan=study.PLAN, sources=sources(), reports=reports, reference_sha256=BENCHMARK,
        strong=STRONG, seed=42, config="601/10/601/30", anchors=4096, evidence="projected conditional names"))
    print("lock", data.encode.sha(LOCK), flush=True)


@torch.inference_mode()
def run(split,commit,lock=None):
    data.setup()
    transfer = split=="tuberlin"
    if transfer:
        valid,hashes = eligible()
        assert valid and lock==data.encode.sha(LOCK)
        frozen = data.evaluate.read(LOCK)
        assert frozen["commit"]==commit and frozen["sources"]==sources() and frozen["reports"]==hashes
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(cache,split)
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = api.ConditionalNameRetrieval(ck,data.base.REF/"anchors.pt",old.fixed_bank())
    groups,errors = {},{}
    for role in ("sketch","photo"):
        rows = paths[role]
        hist = defaultdict(list)
        for j,b in enumerate(old.batches(rows)):
            values = model.encode(b,role)
            if j==0:
                errors[role]=independent.verify_batch(model,rows[:len(b)],role,values)
            for k,v in values.items():
                hist[k].append(v)
            if j%128==0:
                print(role,j,errors,flush=True)
        groups[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in groups[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    q,g = groups["sketch"],groups["photo"]
    metric = (200,200) if split=="sketchy_2" else (0,100)
    hist = defaultdict(list)
    maxima = {"original":0., "outside":0.}
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(len(ql)))
    if not transfer:
        src = study.original.pilot.origin.previous.original.match(paths,ql,gl)
        arrays["source_id"]=src.cpu().numpy()
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        query = {k:v[sl] for k,v in q.items()}
        for key, fn in (("original", old.api.StaticPatchRetrieval.scores), ("outside", model.scores)):
            score = fn(query, g)
            maxima[key] = max(maxima[key], float(score.abs().max()))
            ap = data.evaluate.evaluate_batch(list(zip(score.cpu(),ql[sl],strict=True)),gl,*metric)
            if not transfer:
                diag = study.original.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                ap = torch.cat((ap,diag),1)
            hist[key].append(ap)
        if i%2048==0:
            print("evaluated",i,flush=True)
    results = {}
    for name,vs in hist.items():
        x = arrays[name]=torch.cat(vs).numpy()
        results[name]=dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()))
        if not transfer:
            results[name].update(source=int((x[:,-2]<11).sum()), within=int((x[:,-3]<11).sum()))
        print(name,results[name],flush=True)
    f = data.OUT/f"pixel-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,queries=len(ql),photos=len(gl),classes=classes,
        coverage=coverage,seed=42,branch=study.BRANCH,commit=commit,bank=old.reflected_retrieval.BANK_SHA,anchors=4096,
        device=torch.cuda.get_device_name(),maxima=maxima,errors=errors,results=results,sources=sources(),lock=lock,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=(*data.SPLITS,"freeze","tuberlin"))
    p.add_argument("commit")
    p.add_argument("--lock")
    args = p.parse_args()
    if args.split=="freeze":
        freeze(args.commit)
    else:
        run(args.split,args.commit,args.lock)
