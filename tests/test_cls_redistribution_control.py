from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.cls_redistribution_control import outputs
from tf_sbir.static_patch_read import comparisons,filters


@torch.no_grad()
def test_intervention_matches_pytorch_with_patch_keys_only_and_full_mlp():
    torch.manual_seed(42)
    block = SimpleNamespace(ln_1=nn.LayerNorm(24).double(),ln_2=nn.LayerNorm(24).double(),
        attn=nn.MultiheadAttention(24,4).double(),mlp=nn.Sequential(nn.Linear(24,13),nn.GELU(),nn.Linear(13,24)).double())
    block.attn.in_proj_bias.normal_()
    block.attn.out_proj.bias.normal_()
    block.ln_1.bias.normal_()
    vis = SimpleNamespace(class_embedding=torch.randn(24,dtype=torch.double),ln_pre=nn.LayerNorm(24).double(),
        positional_embedding=torch.randn(10,24,dtype=torch.double),ln_post=nn.LayerNorm(24).double(),
        proj=torch.randn(24,10,dtype=torch.double))
    vis.ln_post.bias.normal_()
    r = SimpleNamespace(visual=vis,blocks=[block])
    seq = torch.randn(10,7,24,dtype=torch.double)
    y,err = outputs(r,seq)
    assert err<1e-12
    z = block.ln_1(seq)
    first = vis.ln_pre(vis.class_embedding+vis.positional_embedding[0])
    for i,q in enumerate((z[:1],block.ln_1(first).expand(1,7,-1))):
        for j in (0,1):
            value,_ = block.attn(q,z[j:],z[j:],need_weights=False)
            h = seq[0]+value[0]
            cls = F.normalize(vis.ln_post(h+block.mlp(block.ln_2(h)))@vis.proj)
            torch.testing.assert_close(cls,y[2*i+j])
    torch.testing.assert_close(y[4:],comparisons(r,seq,filters(r))[0])
    torch.testing.assert_close(outputs(r,seq[:,:1])[0],y[:,:1])
