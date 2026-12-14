"""Trace the fate of each visual gain or loss when candidate word overlap is introduced."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_patch_response import study as pilot
from tf_sbir import lexical_visual_crossings as model

data = pilot.data
BRANCH = "research/lexical-visual-crossings"
PLAN = ("Count every binary relevant-versus-wrong order transition on the fixed pilot, retaining ties. "
        "Also inspect the top K wrong images under the old lexical product as a selected tail. "
        "No change to retrieval scores or choice of method.")


def sources():
    return {**pilot.sources(), **pilot.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,ql,gl,idx,src,visual,_,info = pilot.processed(split)
    n = len(ql)
    k = 200 if split=="sketchy_2" else 100
    arrays = dict(query_index=idx,class_id=ql.numpy(),source_id=src.cpu().numpy(),
                  photos_by_class=torch.bincount(gl).numpy())
    ql, gl = ql.cuda(),gl.cuda()
    t,_,w,like = pilot.common.similarities(q,g,cov,slice(None))
    v = [visual[key][:n] @ visual[key][n:].T for key in ("observed","withheld")]
    assert torch.isfinite(w).all() and (w>0).all()
    full = [((t+x)/2)*like for x in v]
    for tag,(before,after) in (("visual",v),("geometry",full)):
        exact = torch.empty((n,5,2),device="cuda",dtype=torch.long)
        all_pairs = torch.empty((n,243),device="cuda",dtype=torch.long)
        tail = torch.empty_like(all_pairs)
        for i,cls in enumerate(ql.unique()):
            positive = gl==cls
            for rows in (ql==cls).nonzero(as_tuple=True)[0].split(4):
                inputs = (before[rows],after[rows],w[rows],positive)
                exact[rows] = model.direct(*inputs)
                all_pairs[rows],tail[rows] = model.pairs(*inputs,k)
            if i%4==0:
                print(tag,"classes",i+1,flush=True)
        tensor = all_pairs.reshape(n,3,3,3,3,3)
        for j in range(5):
            hist = tensor.movedim(j+1,1).reshape(n,3,-1).sum(2)
            assert torch.equal(hist[:,[2,1]],exact[:,j])
        arrays[tag+"_all"] = all_pairs.cpu().numpy().astype(np.int32)
        arrays[tag+"_tail"] = tail.cpu().numpy().astype(np.int32)
        arrays[tag+"_exact"] = exact.cpu().numpy().astype(np.int32)
        print(tag,int(all_pairs.sum()),int(tail.sum()),flush=True)
    f = data.OUT/f"crossings-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(**info,seed=42,plan=PLAN,sources=sources(),branch=BRANCH,
        commit=commit,label_diagnostic=True,pilot=n,k=k,
        columns=("before","after","before_word","after_word","word"), order=("loss","tie","win"),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
