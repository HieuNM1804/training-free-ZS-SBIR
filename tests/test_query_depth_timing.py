from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.query_depth_timing import timed_queries,scores


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1=nn.LayerNorm(12)
        self.ln_2=nn.LayerNorm(12)
        self.attn=nn.MultiheadAttention(12,3)
        self.mlp=nn.Linear(12,12)

    def forward(self,x):
        h=self.ln_1(x)
        z=x+self.attn(h,h,h,need_weights=False)[0]
        return z+self.mlp(self.ln_2(z))


@torch.no_grad()
def test_all_intermediate_states_are_on_the_same_trajectory():
    torch.manual_seed(42)
    visual=SimpleNamespace(conv1=nn.Conv2d(3,12,4,4),class_embedding=torch.randn(12),
         positional_embedding=torch.randn(5,12),ln_pre=nn.LayerNorm(12),ln_post=nn.LayerNorm(12),proj=torch.randn(12,8))
    reader=SimpleNamespace(visual=visual,blocks=[Block() for _ in range(12)])
    batch=torch.randn(4,3,8,8)
    q,seq=timed_queries(reader,batch)
    x=visual.conv1(batch).flatten(2).transpose(1,2)
    z=visual.ln_pre(torch.cat((visual.class_embedding.expand(4,1,-1),x),1)+visual.positional_embedding).transpose(0,1)
    states=[z[0]]
    for b in reader.blocks[:-1]:
        h=b.ln_1(z)
        r=z+b.attn(h,h,h,need_weights=False)[0]
        z=r+b.mlp(b.ln_2(r))
        states.extend((r[0],z[0]))
    layer=reader.blocks[-1]
    expected=F.linear(layer.ln_1(torch.stack(states)),layer.attn.in_proj_weight[:12],layer.attn.in_proj_bias[:12])
    torch.testing.assert_close(seq,z)
    torch.testing.assert_close(q,expected)
    assert q.shape==(23,4,12)
    assert not any(b.ln_2._forward_pre_hooks for b in reader.blocks)
    mean=torch.randn(23,12)
    mean[0]=q[0,0]
    a=scores(reader,q,seq,mean)
    torch.testing.assert_close(a[0,0],a[0,1])
    sub,tokens=timed_queries(reader,batch[:1])
    torch.testing.assert_close(a[:,:,0],scores(reader,sub,tokens,mean)[:,:,0])
