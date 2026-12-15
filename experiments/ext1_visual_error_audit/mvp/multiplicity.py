"""Read the last patch-writing block with a unit base measure per constant RGB group."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io, incoming
from experiments.ext1_visual_error_audit.mvp import freeze, score


def update(layer, z, sizes):
    padding = F.pad(-sizes.float().log(), (1,0), value=0.)
    t = layer.ln_1(z)
    x = z + layer.attn(t,t,t,need_weights=False,key_padding_mask=padding)[0]
    return x + layer.mlp(layer.ln_2(x))


def validate(layer, z, sizes):
    # A zero log adjustment must reproduce the unmodified frozen block.
    torch.testing.assert_close(update(layer,z,torch.ones_like(sizes)),layer(z),rtol=1e-5,atol=3e-5)
    # Check the actual operation against explicit softmax (including the CLS key).
    t = layer.ln_1(z).transpose(0,1)
    a = layer.attn
    q,k,v = (x.reshape(len(t),50,12,64).transpose(1,2)
             for x in F.linear(t,a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
    mass = F.pad(sizes.float(),(1,0),value=1.)
    p = ((q @ k.transpose(-2,-1))/8).softmax(-1)/mass[:,None,None,:]
    p = p/p.sum(-1,keepdim=True)
    out = (p @ v).transpose(1,2).reshape(len(t),50,768)
    x = z + a.out_proj(out).transpose(0,1)
    ref = x + layer.mlp(layer.ln_2(x))
    torch.testing.assert_close(update(layer,z,sizes),ref,rtol=1e-4,atol=1e-4)


@torch.inference_mode()
def encode(role,commit):
    io.setup()
    ref, meta = freeze.source(role)
    paths = io.paths()[0 if role == "sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD,device="cuda")[:,None,None]
    n, err, changed = 0, 0., 0
    vectors, deltas = [], []
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels",paths),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        sizes = incoming.groups(x)
        z = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)
                     + v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:-2]:
            z = layer(z)
        if j == 0:
            validate(reader.blocks[-2],z[:,:8],sizes[:8])
        z = update(reader.blocks[-2],z,sizes)
        desc = io.fixed.read(reader,z[1:],bank)
        same = (sizes == 1).all(1)
        orig = ref["visual"][n:n+len(b)].cuda()
        if same.any():
            err = max(err,float((orig[same]-desc[same]).abs().max()))
        changed += int((~same).sum())
        vectors.append(desc.cpu())
        deltas.append((orig*desc).sum(1).cpu())
        n += len(b)
        if j%96==0:
            print(role,n,err,flush=True)
    assert n == len(paths) and err < 1e-5
    assert all(not p.requires_grad and p.grad is None for p in v.parameters())
    vec = torch.cat(vectors)
    torch.testing.assert_close(vec.norm(dim=1),torch.ones(n),rtol=0,atol=1e-5)
    f = io.META/("multiplicity-"+role+".pt")
    torch.save(vec,f)
    log = dict(role=role,n=n,changed=changed,identity_error=err,commit=commit,
               avg_cosine=float(torch.cat(deltas).mean()),input=meta["tensors"][role],
               code=io.sha(Path(__file__)),groups=io.sha(Path(incoming.__file__)),sha256=io.sha(f))
    f.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",role,changed,err,log["avg_cosine"],flush=True)


@torch.inference_mode()
def run(commit):
    io.setup()
    logs, tensors = [], []
    for role in ("sketch","photo"):
        f = io.META/("multiplicity-"+role+".pt")
        log = json.loads(f.with_suffix(".json").read_bytes())
        assert io.sha(f)==log["sha256"] and log["commit"]==commit and log["role"]==role
        assert log["code"]==io.sha(Path(__file__)) and log["groups"]==io.sha(Path(incoming.__file__))
        assert log["input"]==freeze.source(role)[1]["tensors"][role]
        logs.append(log)
        tensors.append(torch.load(f,weights_only=True,map_location="cpu").cuda())
    q,g = tensors
    score.run("multiplicity",commit,[__file__,incoming.__file__],lambda sl:q[sl] @ g.T,{},logs)


if __name__=="__main__":
    if sys.argv[1]=="evaluate":
        run(sys.argv[2])
    else:
        encode(sys.argv[1],sys.argv[2])
