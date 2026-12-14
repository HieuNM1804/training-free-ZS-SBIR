from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.paired_patch_support import filters,measure,unit


@torch.no_grad()
def test_fixed_and_dynamic_maps_share_keys_but_differ_in_queries():
    torch.manual_seed(42)
    block = SimpleNamespace(attn=nn.MultiheadAttention(12,3),ln_1=nn.LayerNorm(12))
    block.attn.in_proj_bias.normal_()
    def change_cls(seq):
        return torch.cat((seq[:1]+seq[1:].mean(0,keepdim=True),seq[1:]))
    v = SimpleNamespace(class_embedding=torch.randn(12),positional_embedding=torch.randn(10,12),
         conv1=nn.Conv2d(3,12,4,4),ln_pre=nn.LayerNorm(12))
    reader = SimpleNamespace(visual=v,blocks=[change_cls,block])
    x = torch.randn(5,3,12,12)
    y = measure(reader,x,filters(reader))
    torch.testing.assert_close(y.norm(dim=-1),torch.ones(5,7))
    torch.testing.assert_close(y[:1],measure(reader,x[:1],filters(reader)))
    patch = v.conv1(x).flatten(2).transpose(1,2)
    t = v.ln_pre(torch.cat((v.class_embedding.expand(5,1,-1),patch),1)+v.positional_embedding)
    z = block.ln_1(t).transpose(0,1)
    for j,state in enumerate((change_cls(t.transpose(0,1)),t.transpose(0,1))):
        _,a = block.attn(block.ln_1(state[:1]),z[1:],z[1:],average_attn_weights=False)
        torch.testing.assert_close(unit(a[:,:,0].mean(1)),y[:,4+j])
        torch.testing.assert_close(unit(a[:,:,0].log().mean(1)),y[:,2+j])
    assert not torch.allclose(y[:,2],y[:,3])
    torch.testing.assert_close(unit(torch.ones(4,49)),torch.zeros(4,49))
