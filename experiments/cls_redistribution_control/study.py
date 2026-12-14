"""Direct architecture control for final attention redistribution on the official galleries."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.last_query_specificity import study as earlier
from experiments.static_patch_read import study as primary
from tf_sbir import cls_redistribution_control as model

data = earlier.data
BRANCH = "research/cls-redistribution-control"
PLAN = ("Replicate the attention intervention of arXiv:2604.05971 section 5.2 on OpenAI ViT-B/32. "
        "Cross self-edge presence, initial versus final query, and final CLS versus patch message. "
        "Compare direct cosines on all original Sketchy rows. No anchors, text, controls as method, "
        "or configuration selection. Test the conditional formula and native CLS explicitly.")


def sources():
    return {**earlier.sources(),**primary.sources(),**earlier.pilot.common.sources(
        Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = earlier.pilot.common.capture.reader()
    out,errors = [],[]
    for i,batch in enumerate(earlier.batches(paths["sketch"]+paths["photo"])):
        _,seq = earlier.model.trace(reader,batch)
        vectors,err = model.outputs(reader,seq)
        out.append(vectors)
        errors.append(err)
        if i%96==0:
            print("features",i,flush=True)
    y = torch.cat(out,1)
    n = len(ql)
    peak = torch.stack(errors).max()
    native = torch.cat((q["native"],g["native"]))
    replay = (y[0]-native).abs().max()
    assert torch.isfinite(y).all() and replay<1e-4 and peak<1e-5
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = earlier.pilot.origin.previous.original.match(paths,ql,gl)
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(n),source_id=src.cpu().numpy())
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        for name,z in zip(model.KEYS,y,strict=True):
            score = z[:n][sl] @ z[n:].T
            ap = data.metric(score,ql[sl],gl,split,canonical=i%4096==0)
            diag = earlier.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            hist[name].append(torch.cat((ap,diag),1))
        if i%1024==0:
            print("scored",i,flush=True)
    for name,parts in hist.items():
        v = arrays[name] = torch.cat(parts).numpy()
        results[name] = primary.summarize(v)
        print(name,results[name],flush=True)
    f = data.OUT/f"ar-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,queries=n,photos=len(gl),
        coverage=coverage,device=torch.cuda.get_device_name(),seed=42,anchors=0,commit=commit,branch=BRANCH,
        sources=sources(),plan=PLAN,results=results,error=float(peak),replay=float(replay),
        columns=("AP","P",*earlier.pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
