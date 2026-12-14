from types import SimpleNamespace

import torch
from torch import nn

from tf_sbir import initial_query_controls as model
from tf_sbir.last_query_specificity import project


def reader():
    last = SimpleNamespace(attn=nn.MultiheadAttention(32,4),ln_1=nn.LayerNorm(32))
    last.attn.in_proj_bias.normal_()
    last.ln_1.bias.normal_()
    visual = SimpleNamespace(class_embedding=torch.randn(32),positional_embedding=torch.randn(10,32),
                             ln_pre=nn.LayerNorm(32),ln_post=nn.LayerNorm(32),proj=torch.randn(32,11))
    return SimpleNamespace(blocks=[last],visual=visual)


@torch.no_grad()
def test_constant_terms_and_unchanged_endpoint_descriptors():
    torch.manual_seed(42)
    r = reader()
    f = model.static(r)
    for i,x in enumerate(f):
        torch.testing.assert_close(x,sum((f[b] for b in (1,2,4) if i&b),torch.zeros_like(x)))
    seq,q = torch.randn(10,5,32),torch.randn(2,5,32)
    values,_ = model.project(r,q,seq,f)
    expected = project(r,torch.cat((f[:,None].expand(-1,5,-1),q)),seq)
    torch.testing.assert_close(values[:10],expected)
    single,_ = model.project(r,q[:,:1],seq[:,:1],f)
    torch.testing.assert_close(values[:,0],single[:,0])


def test_conditional_distributions_are_preserved_as_specified():
    torch.manual_seed(42)
    key = torch.randn(3,4,10,8,dtype=torch.float64)
    q = torch.randn(2,3,32,dtype=torch.float64)
    f = torch.randn(8,32,dtype=torch.float64)
    a,_ = model.weights(key,q,f)
    y = dict(zip(model.KEYS,a))
    assert (a>=0).all()
    torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
    ref = y["initial"]
    for k in ("permuted_scale","reassigned","mass_only"):
        torch.testing.assert_close(y[k][...,0],ref[...,0])
    def spread(x):
        return x[...,1:].log().std(-1)
    torch.testing.assert_close(spread(y["permuted_scale"]),spread(ref))
    torch.testing.assert_close(y["reassigned"][...,1:].sort(-1).values,ref[...,1:].sort(-1).values)
    torch.testing.assert_close(spread(y["mass_only"]),torch.zeros_like(ref[...,0]))
    def norm(x):
        return x[...,1:]/x[...,1:].sum(-1,keepdim=True)
    torch.testing.assert_close(norm(y["location_only"]),norm(ref))
    torch.testing.assert_close(y["location_only"][...,0],y["zero"][...,0])
