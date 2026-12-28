"""Read the final patch table without any dependence on the final CLS state."""

import torch
from torch.nn import functional as F

KEYS = ("native","conditional","initial","static")


def filters(reader):
    """Return one fixed linear functional on normalized patch tokens per head."""
    visual = reader.visual
    layer = reader.blocks[-1]
    att = layer.attn
    h = att.num_heads
    wq,wk,_ = att.in_proj_weight.chunk(3)
    bq = att.in_proj_bias.chunk(3)[0]
    w = wq.shape[0]
    c = w//h
    init = visual.ln_pre(visual.class_embedding+visual.positional_embedding[0])
    query = F.linear(layer.ln_1(init),wq,bq).reshape(h,c)
    # The key bias is constant across patch locations and cancels in the softmax.
    return torch.einsum("hc,hcw->hw",query,wk.view(h,c,w))*(c**-.5)


def pool(reader,z,weights):
    """z is the original final block's normalized patch input, batch first."""
    a = reader.blocks[-1].attn
    wv = a.in_proj_weight.chunk(3)[2]
    n,d,w = z.shape
    h,c = a.num_heads,w//a.num_heads
    v = F.linear(z,wv).view(n,d,h,c).transpose(1,2)
    raw = F.linear((weights.unsqueeze(-2) @ v).squeeze(-2).flatten(-2),a.out_proj.weight)
    visual = reader.visual
    return F.normalize(((raw-raw.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj,dim=-1)


def read(reader,patches,bank):
    """patches have shape (49, batch size, width), with no CLS token."""
    z = reader.blocks[-1].ln_1(patches).transpose(0,1)
    return pool(reader,z,F.linear(z,bank).transpose(1,2).softmax(-1))


def comparisons(reader,seq,bank):
    """Full 2 x 2 control. All keys and values come from the original run."""
    layer = reader.blocks[-1]
    a = layer.attn
    wq,wk,_ = a.in_proj_weight.chunk(3)
    bq,bk,_ = a.in_proj_bias.chunk(3)
    d,n,w = seq.shape
    h,c = a.num_heads,w//a.num_heads
    z = layer.ln_1(seq).transpose(0,1)
    init = reader.visual.ln_pre(reader.visual.class_embedding+reader.visual.positional_embedding[0])
    cls = torch.stack((z[:,0],layer.ln_1(init).expand(n,-1)))
    q = F.linear(cls,wq,bq).reshape(2,n,h,1,c)
    k = F.linear(z,wk,bk).reshape(n,d,h,c).transpose(1,2)
    logits = (q @ k.transpose(-2,-1)).squeeze(-2)*(c**-.5)
    mass = logits.softmax(-1)[...,1:]
    spatial = logits[...,1:].softmax(-1)
    direct = pool(reader,z[:,1:],torch.stack((mass[0],spatial[0],mass[1],spatial[1])))
    folded = read(reader,seq[1:],bank)
    return torch.cat((direct[:3],folded[None])),(direct[-1]-folded).abs().max()
