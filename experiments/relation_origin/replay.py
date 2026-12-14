"""Replay asymmetric block 0 to block 8 from pixels, with and without semantic evidence."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import independent
from experiments.patch_relation_geometry import pixels
from experiments.relation_origin import profile, study
from tf_sbir import asymmetric_relation_retrieval as api
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = study.data


def sources():
    return {**profile.sources(), **pixels.sources(),
            **study.previous.original.capture.common.sources(Path(__file__),Path(api.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    file = data.OUT/f"profile-{split}.json"
    info = data.evaluate.read(file)
    assert info["sources"]==profile.sources() and data.encode.sha(file.with_suffix(".npz"))==info["npz_sha256"]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = api.AsymmetricRelationRetrieval(ck, data.base.REF/"anchors.pt")
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(study.CACHE,split)
    assert info["coverage"]==coverage and info["classes"]==classes
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    batches, errors = {},{}
    for role in ("sketch","photo"):
        rows = paths[role]
        hist = defaultdict(list)
        for i, batch in enumerate(threaded_batches(data.encode.Pixels(study.CACHE/"pixels",rows),48,2,True)):
            x = batch.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
            values = encoder.encode((x-mu)/sd,role)
            if not i:
                errors[role] = independent.verify_batch(encoder,rows[:len(batch)],role,values)
            for k,v in values.items():
                hist[k].append(v)
            if i%128==0:
                print(role,i,errors,flush=True)
        batches[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in batches[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    src = study.previous.original.match(paths,ql,gl)
    mk,pk = (200,200) if split=="sketchy_2" else (0,100)
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy())
    results = {}
    for tag, scorer in (("structure",encoder.structure_scores),("combined",encoder.scores)):
        rows = []
        for i in range(0,len(ql),64):
            sl = slice(i,i+64)
            y = scorer({k:v[sl] for k,v in batches["sketch"].items()},batches["photo"])
            ap = data.evaluate.evaluate_batch(list(zip(y.cpu(),ql[sl],strict=True)),gl,mk,pk)
            diag = study.rows(y,src[sl],ql[sl].cuda(),gl.cuda())
            rows.append(torch.cat((ap,diag.cpu()),1))
        r = torch.cat(rows).numpy()
        arrays[tag] = r
        results[tag] = dict(metrics=(100*r[:,:2].mean(0,dtype=float)).tolist(),
                            full=int((r[:,-2]<11).sum()),within=int((r[:,-3]<11).sum()))
        print(tag,results[tag],flush=True)
    with np.load(file.with_suffix(".npz")) as old:
        np.testing.assert_array_equal(old["source_id"],src.cpu().numpy())
        delta = arrays["structure"][:,-3:-1]-old["drawing8_layer00_ranks"]
        flips = np.count_nonzero((arrays["structure"][:,-3:-1]<11)!=(old["drawing8_layer00_ranks"]<11),axis=0)
    out=data.OUT/f"replay-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        sources=sources(),results=results,bank=independent.api.BANK_SHA,
        queries=len(ql),photos=len(gl),seed=42,device=torch.cuda.get_device_name(),branch=study.capture.BRANCH,
        commit=commit,errors=errors,columns=("AP","P",*study.SINGLES),reference=data.encode.sha(file),
        max_rank_change=np.abs(delta).max(0).tolist(),flips=flips.tolist(),npz_sha256=data.encode.sha(out),
        criterion="Both mAPs above 75, higher two-split mean than the fixed local baseline, and better source recall on both splits."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
