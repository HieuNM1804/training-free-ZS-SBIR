import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.last_query_geometry import factor, diagnostic, responses


def test_three_interventions_are_independent_and_exact():
    torch.manual_seed(42)
    log = torch.randn(2,13,5,9,dtype=torch.double)
    self_score = torch.randn(2,13,5,1,dtype=torch.double)
    old = log.clone()
    log[1,0]=0.
    log[0,1]=0.
    logits,mass,scale,unit,err = factor(log,self_score)
    assert err<1e-12 and torch.isfinite(logits).all()
    for i,p in enumerate(logits):
        torch.testing.assert_close(p.sum(-1,keepdim=True),mass[i//4])
        z = p.log()-p.log().mean(-1,keepdim=True)
        std = z.square().mean(-1,keepdim=True).sqrt()
        torch.testing.assert_close(std,scale[i//2%2])
        torch.testing.assert_close(z,scale[i//2%2]*unit[i%2])
    _,replay = diagnostic(log,mass,scale,unit,old[0].softmax(-1))
    assert replay<1e-12


def test_order_stays_fixed_when_only_patch_temperature_changes():
    torch.manual_seed(42)
    log = torch.randn(1,4,6,49,dtype=torch.double)
    log = torch.cat((log,log*3),0)
    own = torch.zeros(2,4,6,1,dtype=torch.double)
    x,mass,scale,unit,err = factor(log,own)
    for i in (0,2,4,6):
        torch.testing.assert_close(x[i],x[i+1])
    report,error = diagnostic(log,mass,scale,unit,log[0].softmax(-1))
    assert err<1e-12 and error<1e-12 and (report[:,6]==0).all()
    assert (report[:,4]>report[:,5]).all()


@torch.no_grad()
def test_attention_query_only_replay_at_fixed_keys():
    torch.manual_seed(42)
    layer = nn.Module()
    layer.attn = nn.MultiheadAttention(12,3).double()
    layer.ln_1 = nn.LayerNorm(12).double()
    nn.init.normal_(layer.attn.in_proj_bias)
    cls = torch.randn(2,4,12,dtype=torch.double)
    patch = torch.randn(7,4,12,dtype=torch.double)
    z,_,error = responses(layer,cls,patch,torch.ones(4,3,7,dtype=torch.double))
    assert error.max()<1e-12
    all_keys = layer.ln_1(torch.cat((cls[:1],patch)))
    p = F.linear(all_keys[1:],layer.attn.in_proj_weight.chunk(3)[2]).reshape(7,4,3,4)
    _,weights = layer.attn(layer.ln_1(cls),all_keys,all_keys,average_attn_weights=False)
    v = torch.einsum("bhls,sbhd->lbhd",weights[:,:,:,1:],p).flatten(2)
    torch.testing.assert_close(z[[0,7]],v @ layer.attn.out_proj.weight.T)
