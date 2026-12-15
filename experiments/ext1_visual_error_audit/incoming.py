"""Diagnostic only. How early do non-constant patches read identical flat patches?"""
from pathlib import Path
import sys
import json
import torch
from torch.nn import functional as F
import numpy as np

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp.freeze import source


def groups(x):
    top = F.max_pool2d(x,32,32).flatten(2).transpose(1,2)
    low = -F.max_pool2d(-x,32,32).flatten(2).transpose(1,2)
    flat = (top == low).all(-1)
    eq = (top[:,:,None] == top[:,None,:]).all(-1) & flat[:,:,None] & flat[:,None,:]
    return eq.sum(-1).clamp_min(1)


def trace(layer, z, repeated):
    a = layer.attn
    t = layer.ln_1(z).transpose(0,1)
    q, k, _ = F.linear(t,a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
    q = q.reshape(len(t),50,12,64).transpose(1,2)
    k = k.reshape(len(t),50,12,64).transpose(1,2)
    # Non-repeated query patches attend to all 50 positions, including CLS.
    prob = ((q @ k.transpose(-2,-1))/8).softmax(-1)
    mass = (prob[:,:,:,1:] * repeated[:,None,None,:]).sum(-1).mean(1)
    distinct = (~repeated).float()
    read = (mass[:,1:]*distinct).sum(1)/distinct.sum(1).clamp_min(1)
    return torch.stack((read,mass[:,0]),1)


@torch.inference_mode()
def main(role, commit):
    io.setup()
    ref,meta = source(role)
    paths = io.paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:,None,None]
    pieces = []
    err = 0.
    n = 0
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels", paths),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        size = groups(x)
        rep = size > 1
        z = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)
                     + v.positional_embedding).transpose(0,1)
        data = [rep.float().sum(1,keepdim=True), size.max(1,keepdim=True).values.float()]
        for layer in reader.blocks[:-1]:
            data.append(trace(layer,z,rep))
            z = layer(z)
        # Native layer 12 is traced for diagnosis but does not drive the retrieval read.
        data.append(trace(reader.blocks[-1],z,rep))
        tokens = reader.blocks[-1].ln_1(z[1:]).transpose(0,1)
        weights = F.linear(tokens,bank).transpose(1,2).softmax(-1)
        data.append((weights.mean(1)*rep).sum(1,keepdim=True))
        orig = io.fixed.pool(reader,tokens,weights)
        err = max(err, float((orig.cpu()-ref["visual"][n:n+len(x)]).abs().max()))
        pieces.append(torch.cat(data,1).cpu())
        n += len(x)
        if j%96==0:
            print(role,n,err,flush=True)
    assert n == len(paths) and err < 1e-6
    stats = torch.cat(pieces).numpy()
    assert stats.shape==(n,27) and np.isfinite(stats).all()
    f = io.OUT/("depth-flat-"+role+".npz")
    np.savez_compressed(f, stats=stats)
    files = [Path(__file__),Path(io.__file__)]
    log = dict(split="sketchy_1",seen=0,role=role,commit=commit,sha256=io.sha(f),
               sources={k.relative_to(io.ROOT).as_posix():io.sha(k) for k in files},
               columns=["repeated_count","max_identical"]+[f"{q}{b}" for b in range(1,13)
                        for q in ("patch","cls")]+["fixed"],max_error=err,input=meta["tensors"][role])
    f.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",role,stats.mean(0),flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
