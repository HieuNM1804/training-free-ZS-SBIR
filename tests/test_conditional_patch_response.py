import torch
from torch import nn

from tf_sbir.conditional_patch_response import split_weights, read
from tf_sbir.successive_patch_writes import messages


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(12)
        self.attn = nn.MultiheadAttention(12,3)
        nn.init.normal_(self.attn.in_proj_bias)
        nn.init.normal_(self.attn.out_proj.bias)


def test_symmetric_mass_and_location_terms_have_expected_null_cases():
    torch.manual_seed(42)
    p,q = torch.randn(2,5,4,7,dtype=torch.double).softmax(-1)
    a,b = split_weights(.25*p,.5*q)
    torch.testing.assert_close(a+b, .25*p-.5*q)
    c,d = split_weights(.5*q,.25*p)
    torch.testing.assert_close(a,-c)
    torch.testing.assert_close(b,-d)
    mass, pos = split_weights(.3*p,.3*q)
    assert mass.abs().max()<1e-12
    mass, pos = split_weights(.25*p,.6*p)
    assert pos.abs().max()<1e-12


@torch.no_grad()
def test_same_patches_and_two_cls_states_match_two_separate_last_reads():
    torch.manual_seed(42)
    cls = torch.randn(2,5,12,dtype=torch.double)
    patches = torch.randn(8,5,12,dtype=torch.double)
    block = Block().double()
    v,err = read(block,cls,patches)
    assert err<1e-12
    off, on = [(a[2]-a[0]) for a in [messages(block,x,patches) for x in cls]]
    torch.testing.assert_close(v[0],off-on)
    torch.testing.assert_close(v[0],v[1]+v[2])
    torch.testing.assert_close(v[3],on)
    torch.testing.assert_close(v[4],off)
    y,_ = read(block,cls[:,2:3],patches[:,2:3])
    torch.testing.assert_close(v[:,2:3],y)
    order = torch.randperm(len(patches))
    shuffled,_ = read(block,cls,patches[order])
    torch.testing.assert_close(v,shuffled)
    same,_ = read(block,cls[0:1].expand_as(cls),patches)
    assert same[:3].abs().max()<1e-12
