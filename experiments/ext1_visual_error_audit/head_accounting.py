"""Exact 12x12 head contribution to four contrasts of the original Ext-1 cosine.

Labels only form diagnostics on previously computed descriptors and rankings.
A head product is normalized by the two full-vector norms, never by its own norm.
"""
from pathlib import Path
import sys
import json
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, audit
from experiments.ext1_visual_error_audit.mvp import freeze


def decompose(role):
    values, old, op, log = freeze.cached(role)
    hmap = freeze.linear(torch.eye(768, device="cuda"),op).reshape(12,64,512)
    parts, norms = [], []
    ref = old["visual"].cuda()
    for lo in range(0,len(ref),256):
        sl = slice(lo,lo+256)
        a = old["attention"][sl].cuda()
        y = (a.unsqueeze(-2) @ values[sl].cuda()).squeeze(-2)
        t = torch.einsum("bhd,hde->bhe",y,hmap)
        length = t.sum(1).norm(dim=-1)
        parts.append(t/length[:,None,None])
        norms.append(length)
    v = torch.cat(parts)
    err = float((v.sum(1)-ref).abs().max())
    assert err<1e-5,err
    return ref,v,torch.cat(norms),err,log


def contrast(qh, gh, query, weights, scalar):
    # Return an unpooled block matrix per query, with a direct sum check.
    mat = weights @ gh.flatten(1)
    by_head = qh[query] @ mat.reshape(len(query),12,512).transpose(1,2)
    torch.testing.assert_close(by_head.sum((1,2)),scalar,rtol=0,atol=4e-6)
    return by_head


@torch.inference_mode()
def main(commit):
    io.setup()
    q, qh, nq, erq, mq = decompose("sketch")
    g, gh, ng, erg, mg = decompose("photo")
    _, gl, src = io.labels()
    labels = gl[src]
    c = gl.bincount()[labels].cuda().float()[:,None]
    all_g, sr, cl = gl.cuda(),src.cuda(),labels.cuda()
    h = torch.arange(1,len(g)+1,device="cuda",dtype=torch.double)
    costs, totals, table = [], [], []
    for lo in range(0,len(q),64):
        ix = torch.arange(lo,min(lo+64,len(q)),device="cuda")
        sim = q[ix] @ g.T
        rank = audit.order(sim).cuda().long()
        order = rank.argsort(1)
        hit = all_g[None,:]==cl[ix,None]
        hits = hit.gather(1,order)
        cost = (hits/h)/c[ix]
        neg = (~hits)*cost.flip(1).cumsum(1).flip(1)
        pos = cost*(~hits).cumsum(1)
        torch.testing.assert_close(neg.sum(1),pos.sum(1),atol=1e-9,rtol=0)
        inv = (neg-pos).gather(1,rank-1).float()
        miss = (~hit).float()/(len(g)-c[ix])
        target = torch.zeros_like(sim).scatter_(1,sr[ix,None],1.)
        same = (hit.float()-target)/(c[ix]-1)
        vals, full = [], []
        for w in (miss,same-miss,target-same,inv):
            scalar = (sim*w).sum(1)
            vals.append(contrast(qh,gh,ix,w,scalar))
            full.append(scalar)
        table.append(torch.stack(vals,1).cpu())
        totals.append(torch.stack(full,1).cpu())
        costs.append(neg.sum(1).cpu())
        if lo%4096==0:
            print(lo,flush=True)
    m = torch.cat(table).double()
    loss = torch.cat(costs)
    print("decomposition error",erq,erg,"AP loss",float(loss.mean()),flush=True)
    print("totals",m.sum((-2,-1)).mean(0).tolist(),
          "same head",m.diagonal(dim1=2,dim2=3).sum(2).mean(0).tolist(),flush=True)
    # Store per-query diagonal, per-head row / column and exact totals only.
    # No classifier is fitted to the contribution table.
    f = io.OUT/"head-accounting.npz"
    np.savez_compressed(f,class_id=labels.numpy(),source_id=src.numpy(),loss=loss.numpy(),
                        total=torch.cat(totals).numpy(),diagonal=m.diagonal(dim1=2,dim2=3).numpy(),
                        row=m.sum(3).numpy(),col=m.sum(2).numpy(),average=m.mean(0).numpy(),
                        sketch_component_norm=qh.norm(dim=2).cpu().numpy(),
                        photo_component_norm=gh.norm(dim=2).cpu().numpy(),
                        sketch_norm=nq.cpu().numpy(),photo_norm=ng.cpu().numpy())
    files=[__file__,io.__file__,audit.__file__,freeze.__file__]
    log = dict(commit=commit,split="sketchy_1",seen=0,sha256=io.sha(f),cache=[mq,mg],
               contrasts=["wrong","other positive minus wrong","source minus other positive",
                          "inverted wrong minus right, AP-weighted"],
               errors=[erq,erg],sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in files})
    f.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
