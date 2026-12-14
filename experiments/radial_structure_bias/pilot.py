"""Test whether excluding accidental radial matches helps category retrieval."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.radial_structure_bias import study
from experiments.patch_relation_geometry import cross
from experiments.paired_domain_geometry import probe

data=study.data


def sources():
    return {**study.sources(), **cross.sources(), **study.origin.previous.original.capture.common.sources(
        Path(__file__),Path(probe.__file__))}


def candidates(q,g,grid):
    yield "base",None,None
    for tag,x,y in study.alternatives(q,g,grid):
        yield tag,x,y
        if tag=="residual":
            # A score with the original angular amplitude, but the original spatial directions.
            yield "equal_strength",q*x.norm(dim=1,keepdim=True),g*y.norm(dim=1,keepdim=True)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    file=data.OUT/f"radial-{split}.json"
    meta=data.evaluate.read(file)
    assert meta["sources"]==study.sources() and meta["npz_sha256"]==data.encode.sha(file.with_suffix(".npz"))
    q,g,cov,src,ql,gl,paths,classes,coverage,_,bank,err,replay=cross.inputs(split)
    idx=probe.pilot(paths["sketch"])
    left,right=study.inputs(paths,split)
    grid=study.origin.capture.prior.method.PatchRelations(device="cuda")
    categories=ql.cuda()[idx]
    gallery=gl.cuda()
    fields=dict(query_index=idx,class_id=categories.cpu().numpy(),source_id=src[idx].cpu().numpy())
    report={}
    base=torch.cat([cross.similarities(q,g,cov,idx[i:i+64])["local"] for i in range(0,len(idx),64)])
    for tag,x,y in candidates(left[idx],right,grid):
        mat=base if x is None else base*(x@y.T-1).exp()
        assert torch.isfinite(mat).all() and mat.abs().max()<=1+1e-6
        m=torch.cat([data.metric(mat[i:i+64],ql[idx[i:i+64]],gl,split,canonical=i==0)
                     for i in range(0,len(idx),64)])
        z=study.origin.rows(mat,src[idx],categories,gallery)
        fields[tag]=torch.cat([m,z.cpu()],1).numpy()
        report[tag]=dict(metrics=study.origin.avg(100*m.double()),full=int((z[:,5]<11).sum()),within=int((z[:,4]<11).sum()))
        print(tag,report[tag],flush=True)
    out=data.OUT/f"pilot-{split}.npz"
    np.savez_compressed(out,**fields)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        queries=len(idx),photos=len(gl),bank=bank["bank_sha256"],commit=commit,results=report,
        sources=sources(),branch=study.BRANCH,device=torch.cuda.get_device_name(),
        b1_error=err,replay=replay,npz_sha256=data.encode.sha(out),seed=42,reference=data.encode.sha(file),
        columns=("AP","P",*study.origin.SINGLES),primary="residual",
        rule="Require residual mean mAP above base, direct, shuffled and equal strength controls for a full run."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
