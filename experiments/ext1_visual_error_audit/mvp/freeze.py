"""Cache the frozen final-layer patch values for one split. No retrieval choices here."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io


def linear(z, op):
    raw = F.linear(z, op["out"])
    return ((raw - raw.mean(-1, keepdim=True)) * op["gain"]) @ op["proj"]


def pool(values, weights, op):
    return linear((weights.unsqueeze(-2) @ values).squeeze(-2).flatten(-2), op)


def source(role):
    assert role in io.COVERAGE
    meta = json.loads((io.OUT/"zero.json").read_bytes())
    assert meta["seen"] == 0 and meta["split"] == "sketchy_1" and meta["coverage"] == io.COVERAGE
    f = io.META/(role+".pt")
    assert io.sha(f) == meta["tensors"][role]
    return torch.load(f, weights_only=True, map_location="cpu", mmap=True), meta


def cached(role):
    old, meta = source(role)
    cache = io.META/(role+"-values.pt")
    log = json.loads(cache.with_suffix(".json").read_bytes())
    assert log["input"] == meta["tensors"][role] and log["checkpoint"] == io.visual.CHECKPOINT_SHA
    assert log["source"] == io.sha(Path(__file__)) and log["sha256"] == io.sha(cache)
    data = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    return data["values"], old, {k: v.cuda() for k,v in data["op"].items()}, log


@torch.inference_mode()
def freeze(role):
    io.setup()
    old, meta = source(role)
    paths = io.paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    layer = reader.blocks[-1]
    att = layer.attn
    op = {"out": att.out_proj.weight, "gain": v.ln_post.weight, "proj": v.proj}
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:,None,None]
    values = torch.empty(len(paths), 12, 49, 64, dtype=torch.float32)
    errors = torch.zeros(2)
    n = 0
    for j, b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels", paths),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        z = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)
                     + v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:
            z = block(z)
        t = layer.ln_1(z[1:]).transpose(0,1)
        a = F.linear(t, bank).transpose(1,2).softmax(-1)
        val = F.linear(t, att.in_proj_weight.chunk(3)[2]).view(len(t),49,12,64).transpose(1,2)
        ref = F.normalize(pool(val, a, op), dim=-1)
        sl = slice(n, n+len(t))
        errors = torch.maximum(errors, torch.stack(((old["attention"][sl]-a.cpu()).abs().max(),
                                 (old["visual"][sl]-ref.cpu()).abs().max())))
        assert errors.max() < 1e-6, errors
        values[sl].copy_(val)
        n += len(t)
        if j%64 == 0:
            print(role, n, errors.tolist(), flush=True)
    assert n == len(old["visual"]) == len(paths)
    assert not any(p.requires_grad or p.grad is not None for p in v.parameters())
    f = io.META/(role+"-values.pt")
    torch.save(dict(values=values, op={k: t.cpu() for k,t in op.items()}), f)
    log = dict(split="sketchy_1", role=role, n=n, source=io.sha(Path(__file__)),
               input=meta["tensors"][role], sha256=io.sha(f), checkpoint=io.visual.CHECKPOINT_SHA,
               max_error=errors.tolist(), gpu=torch.cuda.get_device_name())
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", log, flush=True)


if __name__ == "__main__":
    freeze(sys.argv[1])
