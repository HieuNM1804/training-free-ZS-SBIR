"""Weight-only geometry of the final 49-to-one read, evaluated on fixed rankings."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, audit
from experiments.ext1_visual_error_audit.mvp import freeze


def transfer():
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    layer = reader.blocks[-1]
    att = layer.attn
    B = freeze.linear(torch.eye(768, device="cuda", dtype=torch.double),
                      {"out":att.out_proj.weight.double(), "proj":reader.visual.proj.double(),
                       "gain":reader.visual.ln_post.weight.double()})
    # A perturbation that is identical at every normalized patch shifts
    # every key of one head by the same amount, leaving all attention fixed.
    V = att.in_proj_weight.chunk(3)[2].double()
    return V.T @ B


def evaluate(q, g, axes, src, gl):
    c = gl.bincount()[gl[src]].cuda()
    pos, labels = gl.cuda(),gl[src].cuda()
    qx, gx = q.double()@axes, g.double()@axes
    # Orthogonal decomposition of the original cosine only. Do not adjust scores.
    h = torch.arange(1,len(g)+1,device="cuda",dtype=torch.double)
    result = []
    for lo in range(0,len(q),64):
        sl = slice(lo,lo+64)
        score = q[sl]@g.T
        rank = audit.order(score).long().cuda()
        order = rank.argsort(1)
        hit = labels[sl,None]==pos[None,:]
        hits = hit.gather(1,order)
        costs = (hits/h)/c[sl,None]
        wp = costs*(~hits).cumsum(1)
        wn = (~hits)*costs.flip(1).cumsum(1).flip(1)
        iv = (wn-wp).gather(1,rank-1)
        ng = (~hit).double()/(len(g)-c[sl,None])
        source = torch.zeros_like(ng).scatter_(1,src[sl,None].cuda(),1.)
        other = (hit.double()-source)/(c[sl,None]-1)
        out = [wp.sum(1,keepdim=True)]
        for w in (ng,other-ng,source-other,iv):
            prod = qx[sl]*(w@gx)
            marg = prod.reshape(len(prod),8,64).sum(2)
            torch.testing.assert_close(marg.sum(1),(score*w).sum(1),rtol=0,atol=5e-6)
            out.append(marg)
        result.append(torch.cat(out,1).cpu())
        if lo%4096==0:
            print(lo,flush=True)
    return torch.cat(result).numpy(),qx.square().mean(0).view(8,64).sum(1),gx.square().mean(0).view(8,64).sum(1)


@torch.inference_mode()
def main(commit):
    io.setup()
    M = transfer()
    _,s,vt = torch.linalg.svd(M,full_matrices=False)
    orig,info = freeze.source("sketch")
    q, g = orig["visual"].cuda(), freeze.source("photo")[0]["visual"].cuda()
    _,gl,src = io.labels()
    data,qs,gs = evaluate(q,g,vt.T,src,gl)
    print("spectrum",s.view(8,64).mean(1).tolist(),flush=True)
    print("energy",qs.tolist(),gs.tolist(),flush=True)
    print("margins",data.mean(0)[1:].reshape(4,8),flush=True)
    f = io.OUT/"weight-diagnostic.npz"
    np.savez_compressed(f,stats=data,sv=s.cpu().numpy(),query_energy=qs.cpu().numpy(),
                        photo_energy=gs.cpu().numpy(),source_id=src.numpy(),class_id=gl[src].numpy())
    scripts=[__file__,io.__file__,audit.__file__,freeze.__file__]
    meta = dict(split="sketchy_1",seen=0,inputs=info["tensors"],checkpoint=io.visual.CHECKPOINT_SHA,
                commit=commit,sha256=io.sha(f),sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in scripts})
    f.with_suffix(".json").write_text(json.dumps(meta,indent=2))
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
