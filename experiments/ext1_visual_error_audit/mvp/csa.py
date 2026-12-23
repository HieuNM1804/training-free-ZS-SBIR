"""Paired transfer of SCLIP's CSA (Wang et al., ECCV 2024, Eq. 3).
Visual module reference: https://github.com/wangf3014/SCLIP/blob/main/clip/model.py
The within-image moment constraint adapts the normalization idea of Huang & Belongie, ICCV 2017.
"""
from pathlib import Path
import sys
import json
import hashlib
import time
import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

BRANCH = "research/sbir-csa-moments"
NAMES = ("native","csa12","fixed","csa11","csa11_half","preserve")
PROTOCOL = io.ROOT/"docs/results/ext1-visual-error-audit/csa-protocol.md"


def corr(layer, sequence, validate=False):
    # All 50 tokens participate as keys. The paper sums the two probability maps.
    a = layer.attn
    t = layer.ln_1(sequence)
    length,batch,width = t.shape
    h = a.num_heads
    c = width // h
    blocks = F.linear(t,a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
    q,k,v = [b.reshape(length,batch,h,c).permute(1,2,0,3) for b in blocks]
    def weights(u):
        return ((u@u.transpose(2,3))*(c**-.5)).softmax(3)
    raw = ((weights(q)+weights(k))@v).permute(2,0,1,3).reshape(length,batch,width)
    out = a.out_proj(raw)
    if validate:
        # Independent reference following official flattened batch/head order.
        q0,k0,v0 = [b.contiguous().view(length,batch*h,c).transpose(0,1) for b in blocks]
        p = sum((torch.bmm(u,u.transpose(1,2))*(c**-.5)).softmax(-1) for u in (q0,k0))
        check = a.out_proj(torch.bmm(p,v0).transpose(0,1).contiguous().view(length,batch,width))
        torch.testing.assert_close(p.sum(-1),torch.full_like(p[...,0],2.),rtol=0,atol=1e-6)
        torch.testing.assert_close(out,check,rtol=1e-6,atol=2e-5)
    return out, a.out_proj(.5*raw)


def preserve(x,y):
    # Shape [49,batch,width]. No statistics from any other example.
    sx,mx = torch.std_mean(x.double(),dim=0,correction=0,keepdim=True)
    sy,my = torch.std_mean(y.double(),dim=0,correction=0,keepdim=True)
    z = torch.where(sy>0, mx + (y.double()-my)*(sx/torch.where(sy>0,sy,1.)), x.double())
    out = z.float()
    sz,mz = torch.std_mean(out,dim=0,correction=0,keepdim=True)
    err = torch.stack([(mz-mx).abs().max(),(sz-sx).abs().max(),(sy==0).sum()]).double()
    return out,err


def finish(layer,x):
    return x+layer.mlp(layer.ln_2(x))


@torch.inference_mode()
def run(role,revision):
    io.setup()
    ref,info = freeze.source(role)
    files = io.paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD,device="cuda")[:,None,None]
    early, final = reader.blocks[-2:]
    out = {k:[] for k in NAMES}
    n = 0
    errors = torch.zeros(6,dtype=torch.double)
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels",files),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        y = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)
                     + v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:-2]:
            z = layer(z)
        # Direct reference and adapted read all reuse the same first ten blocks.
        native = early.attention(early.ln_1(z))
        csa,half = corr(early,z,j==0)
        bound,err = preserve(native[1:],csa[1:])
        errors[:2]=torch.maximum(errors[:2],err[:2].cpu())
        errors[2]+=err[2].cpu()
        original = finish(early,z+native)
        def cls(h):
            return F.normalize(v.ln_post(h[0]) @ v.proj,dim=-1)
        def read_delta(h):
            return io.fixed.read(reader,finish(early,z[1:]+h),bank)
        tup = {"native":cls(final(original)),
               "csa12":cls(finish(final,original+corr(final,original,j==0)[0])),
               "fixed":io.fixed.read(reader,original[1:],bank),
               "csa11":read_delta(csa[1:]), "csa11_half":read_delta(half[1:]),
               "preserve":read_delta(bound)}
        errors[3] = max(float(errors[3]),float((tup["fixed"].cpu()-ref["visual"][n:n+len(x)]).abs().max()))
        if j==0:
            errors[4] = float((tup["native"]-F.normalize(v((x-mu)/sd),dim=1)).abs().max())
            # Invariance to which other images share the computational batch.
            solo,_ = preserve(native[1:,:1],csa[1:,:1])
            errors[5] = float((solo-bound[:,:1]).abs().max())
        for k,vec in tup.items():
            torch.testing.assert_close(vec.norm(dim=1),torch.ones_like(vec[:,0]),rtol=0,atol=1e-5)
            out[k].append(vec.cpu())
        n+=len(x)
        if j%64==0:
            print(role,n,errors.tolist(),flush=True)
    assert n == len(files) and max(errors[[0,1,3,4,5]])<2e-5,errors
    assert all(not p.requires_grad and p.grad is None for p in v.parameters())
    path=io.META/("csa-"+role+".pt")
    torch.save({k:torch.cat(v) for k,v in out.items()},path)
    log=dict(source=io.sha(Path(__file__)),plan=io.sha(PROTOCOL),reference=info["tensors"][role],
             errors=errors.tolist(),n=n,sha256=io.sha(path),role=role,base_commit=revision,branch=BRANCH)
    path.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",role,n,errors.tolist(),flush=True)


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])
