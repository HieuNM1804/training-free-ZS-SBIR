from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.last_query_specificity import probes, project


def test_mean_and_within_reference_interventions():
    torch.manual_seed(42)
    query = torch.randn(3,8,18,dtype=torch.double)
    center = query[:2].mean(1)
    states,z = probes(query,center)
    torch.testing.assert_close(states[2]+states[3]-states[0],states[1])
    torch.testing.assert_close(states[2]*2-states[1],states[4])
    torch.testing.assert_close(states[2].mean(0),center[1])
    torch.testing.assert_close(states[3].mean(0),center[0])
    torch.testing.assert_close(states[5].mean(0),center[0])
    torch.testing.assert_close(states[6].mean(0),center[1])
    torch.testing.assert_close(z[:,5],z[:,4]+2*z[:,2]-z[:,3])
    torch.testing.assert_close(z[:,1].square()-z[:,0].square(),z[:,4]+2*z[:,9]*z[:,0])
    torch.testing.assert_close(z[:,2].mean(),z[:,3].mean())
    single,s = probes(query[:,2:3],center)
    torch.testing.assert_close(single[:,0],states[:,2])
    torch.testing.assert_close(s[0],z[2])


@torch.no_grad()
def test_native_and_uniform_match_direct_patch_messages():
    torch.manual_seed(42)
    a = nn.MultiheadAttention(18,3).double()
    nn.init.normal_(a.in_proj_bias)
    block = SimpleNamespace(attn=a,ln_1=nn.LayerNorm(18).double())
    visual = SimpleNamespace(ln_post=nn.LayerNorm(18).double(),proj=torch.randn(18,9,dtype=torch.double))
    visual.ln_post.weight.normal_()
    reader = SimpleNamespace(visual=visual,blocks=[block])
    x = torch.randn(7,4,18,dtype=torch.double)
    h = block.ln_1(x)
    q = F.linear(h[0],a.in_proj_weight[:18],a.in_proj_bias[:18])
    y = project(reader,torch.stack((q,torch.zeros_like(q))),x)
    _,p = a(h[:1],h,h,average_attn_weights=False)
    vals = F.linear(h[1:],a.in_proj_weight[-18:]).reshape(6,4,3,6)
    for i,prob in enumerate((p[:,:,0,1:],torch.ones_like(p[:,:,0,1:])/7)):
        v = torch.einsum("bhs,sbhd->bhd",prob,vals).flatten(1)
        z = v @ a.out_proj.weight.T
        ref = ((z-z.mean(1,keepdim=True))*visual.ln_post.weight) @ visual.proj
        torch.testing.assert_close(y[i],F.normalize(ref))
