from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.static_patch_read import filters,read,comparisons


def tiny():
    ln = nn.LayerNorm(24).double()
    att = nn.MultiheadAttention(24,4).double()
    att.in_proj_bias.normal_()
    att.out_proj.bias.normal_()
    ln.bias.normal_()
    last = SimpleNamespace(attn=att,ln_1=ln)
    visual = SimpleNamespace(ln_pre=nn.LayerNorm(24).double(),class_embedding=torch.randn(24,dtype=torch.double),
         positional_embedding=torch.randn(10,24,dtype=torch.double),ln_post=nn.LayerNorm(24).double(),
         proj=torch.randn(24,11,dtype=torch.double))
    visual.ln_post.weight.normal_()
    return SimpleNamespace(visual=visual,blocks=[last])


@torch.no_grad()
def test_folded_spatial_filters_match_standard_cross_attention():
    torch.manual_seed(42)
    r = tiny()
    block = r.blocks[-1]
    v,a = r.visual,block.attn
    x = torch.randn(9,7,24,dtype=torch.double)
    cls = v.ln_pre(v.class_embedding+v.positional_embedding[0])
    q = block.ln_1(cls.expand(1,7,24))
    z = block.ln_1(x)
    y,_ = a(q,z,z,need_weights=False)
    message = y[0]-a.out_proj.bias-a.out_proj.weight @ a.in_proj_bias.chunk(3)[-1]
    reference = F.normalize(((message-message.mean(-1,keepdim=True))*v.ln_post.weight) @ v.proj)
    folded = read(r,x,filters(r))
    torch.testing.assert_close(folded,reference)
    torch.testing.assert_close(read(r,x[:,:1],filters(r)),folded[:1])
    torch.testing.assert_close(read(r,x.flip(0),filters(r)),folded)
    a.in_proj_bias[24:].normal_()
    torch.testing.assert_close(read(r,x,filters(r)),folded)


@torch.no_grad()
def test_final_cls_only_affects_conditions_that_use_it():
    torch.manual_seed(42)
    r = tiny()
    seq = torch.randn(10,5,24,dtype=torch.double)
    weights = filters(r)
    y,e = comparisons(r,seq,weights)
    seq[0].normal_()
    other,err = comparisons(r,seq,weights)
    assert max(e,err)<1e-12
    torch.testing.assert_close(y[3],other[3])
    for i in range(3):
        assert not torch.allclose(y[i],other[i])
