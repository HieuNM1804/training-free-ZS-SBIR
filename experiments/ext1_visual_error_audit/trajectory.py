"""Two untrained readouts along the natural ViT path. No score selection."""
from pathlib import Path
import json
import sys

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze


STAGES = ["input"] + [name+str(layer) for layer in range(1,13) for name in ("attention", "mlp")]
PLAN = ("Read CLS through the same final normalization and projection at every stage. "
        "Read patches via the original fixed prefix at every stage through block 11. "
        "Contrast class and source evidence after subtracting other photos in the same class. "
        "Decompose each change exactly into sketch and photo changes using midpoint bilinearity. "
        "These are diagnostic readouts, not new retrieval baselines or an ensemble.")


@torch.inference_mode()
def extract(role, commit):
    io.setup()
    old, meta = freeze.source(role)
    files = io.paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD,device="cuda")[:,None,None]
    n = 0
    out = {key: torch.empty(depth,len(files),512) for key,depth in (("patch",23),("cls",25))}
    max_error = 0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels",files),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        y = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)
                     + v.positional_embedding).transpose(0,1)
        table, cls = [], []
        def observe(h):
            cls.append(F.normalize(v.ln_post(h[0]) @ v.proj, dim=-1))
            if len(table)<23:
                table.append(io.fixed.read(reader,h[1:],bank))
        observe(z)
        for layer in reader.blocks:
            z = z + layer.attention(layer.ln_1(z))
            observe(z)
            z = z + layer.mlp(layer.ln_2(z))
            observe(z)
        if j==0:
            full = F.normalize(v((x-mu)/sd),dim=-1)
            torch.testing.assert_close(cls[-1],full,rtol=0,atol=1e-5)
        sl = slice(n,n+len(x))
        for name,values in (("cls",cls), ("patch",table)):
            vec = torch.stack(values)
            assert vec.shape==out[name][:,sl].shape
            torch.testing.assert_close(vec.norm(dim=-1),torch.ones_like(vec[...,0]),rtol=0,atol=1e-5)
            out[name][:,sl].copy_(vec)
        max_error = max(max_error,float((out["patch"][-1,sl]-old["visual"][sl]).abs().max()))
        assert max_error < 1e-6
        n+=len(x)
        if j%64==0:
            print(role,n,max_error,flush=True)
    assert n == len(files) and len(reader.blocks)==12
    assert all(not p.requires_grad and p.grad is None for p in v.parameters())
    f = io.META/("trajectory-"+role+".pt")
    torch.save(out,f)
    data = dict(commit=commit,seed=42,plan=PLAN,stages=STAGES,role=role,count=n,split="sketchy_1",
                seen=0,sha256=io.sha(f),maximum_patch_error=max_error,source=io.sha(Path(__file__)),
                checkpoint=meta["checkpoint"],input=meta["tensors"][role])
    f.with_suffix(".json").write_text(json.dumps(data,indent=2))
    print("ready",role,n,max_error,data["sha256"],flush=True)


def read(role, kind):
    path = io.META/("trajectory-"+role+".pt")
    m = json.loads(path.with_suffix(".json").read_bytes())
    assert m["role"]==role and m["split"]=="sketchy_1" and m["seen"]==0
    assert m["source"] == io.sha(Path(__file__)) and m["sha256"]==io.sha(path)
    assert m["input"]==freeze.source(role)[1]["tensors"][role]
    return torch.load(path,weights_only=True,mmap=True,map_location="cpu")[kind],m


if __name__=="__main__":
    extract(sys.argv[1],sys.argv[2])
