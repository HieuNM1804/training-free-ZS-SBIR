"""Sensitivity to the choice of redraw. Independent of the photo order, Ext-1 only."""

import sys
from pathlib import Path
import numpy as np
import torch
from experiments.ext1_visual_error_audit import capture as io, audit, inversions


PLAN = ("Actual vs random same-class displacement. For each of 4 panels (seeds 42-45), replace the "
        "redraws by 12 draws of different source IDs in the class, without replacement, "
        "then take a uniform drawing per alternative source. Only diagnoses stored inversions. "
        "Do not select, aggregate or change any retrieval scores.")


def alternatives(ql,src,num,seed):
    rng = np.random.default_rng(seed)
    by_class = [src[ql==i].unique().numpy() for i in range(25)]
    groups = {i:torch.where(src==i)[0].numpy() for i in src.unique().tolist()}
    table = []
    for i,s in enumerate(src.tolist()):
        all_ids = by_class[ql[i].item()]
        choice = rng.choice(all_ids[all_ids!=s],num,replace=False)
        table.append([num,*[int(groups[k][rng.integers(len(groups[k]))]) for k in choice]])
    table = torch.tensor(table,dtype=torch.int32)
    assert (src[table[:,1:].long()]!=src[:,None]).all()
    assert (ql[table[:,1:].long()]==ql[:,None]).all()
    return table.cuda()


@torch.inference_mode()
def run(seeds,commit):
    io.setup()
    q,g = io.features("zero")
    names,gl,src = io.labels()
    ql = gl[src]
    ids,src_id = src.unique(return_inverse=True)
    n,m,c = len(q),len(g),len(names)
    sizes = gl.bincount()
    p = int(sizes.max())
    order = torch.full((c,p),m,dtype=torch.long)
    for j,k in enumerate(sizes.tolist()):
        order[j,:k] = torch.where(gl==j)[0]
    ranks = []
    for x in (q,g[ids]):
        for z in x.split(64):
            r = audit.order(z@g.T)
            ranks.append(torch.nn.functional.pad(r,(0,1),value=32767)[:,order.flatten()])
    ranks = torch.cat(ranks).contiguous().cuda()
    cls,source,size = ql.int().cuda(),src_id.int().cuda(),sizes[ql].cuda()
    shifts = []
    for seed in seeds:
        peers = alternatives(ql,src,12,seed)
        rows = []
        for i in range(0,n,64):
            k = min(n-i,64)
            sl = slice(i,i+k)
            counts = inversions.counts(ranks,source,cls,peers,i,k,p,c)
            pos = cls[sl,None].long()*p+torch.arange(p,device="cuda")
            rank = ranks[sl].gather(1,pos).double()
            counts *= (rank<32767)[:,:,None,None]
            parts = audit.split_loss(counts,peers[sl,0])/(size[sl,None]*rank)[:,:,None,None]
            rows.append(parts.sum((1,2)).cpu())
        shifts.append(torch.cat(rows))
        print(seed,shifts[-1].mean(0),flush=True)
    f = io.OUT/f"peer-{seeds[0]}.npz"
    np.savez_compressed(f,loss=torch.stack(shifts).numpy(),seeds=seeds,class_id=ql.numpy(),source_id=src.numpy())
    io.json.dump(dict(plan=PLAN,commit=commit,code=io.sha(Path(__file__)),sha256=io.sha(f),
                      split="sketchy_1",device=torch.cuda.get_device_name()),f.with_suffix(".json").open("w"),indent=2)
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    start = int(sys.argv[1])
    run([start,start+1],sys.argv[2])
