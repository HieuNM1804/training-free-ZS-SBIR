"""Synthetic tests for the two exact finite normalization changes."""

import torch
from torch.nn import functional as F

from tf_sbir import affine_prompt_residual as model


def sample():
    g = torch.Generator().manual_seed(19)
    def normal(*shape):
        return torch.randn(*shape,generator=g,dtype=torch.double)
    return normal(2,9,7),normal(7),normal(7),normal(7,5),torch.tensor([2,3,4,2,5,2,3,4,4])


def test_exact_and_reversal():
    x,a,b,p,l = sample()
    y,v = model.decomposition(x,a,b,p)
    direct = F.normalize(F.layer_norm(x,(7,),a,b)@p,dim=-1)
    torch.testing.assert_close(y,direct)
    torch.testing.assert_close(v.sum(0),direct[1]-direct[0])
    y1,v1 = model.decomposition(x.flip(0),a,b,p)
    torch.testing.assert_close(y1,direct.flip(0))
    torch.testing.assert_close(v1,-v)


def test_common_translation_does_not_remain_common_after_normalization():
    x,a,b,p,l = sample()
    x[1] = x[0]+torch.arange(7,dtype=x.dtype)
    z,t,j = model.banks(x,a,b,p,l)
    torch.testing.assert_close(z[0],z[1])
    torch.testing.assert_close(z[2,0],z[2,1])
    assert model.centered(model.diff(z[0])).norm()>.01
    assert t[1].norm()<1e-9
    assert torch.equal(l[j],l)
    assert torch.equal(j.sort().values,torch.arange(len(j)))
    assert (j==torch.arange(len(j))).sum()==1


def test_mean_logit_cancels_and_guarded_interactions_sum():
    x,a,b,p,l = sample()
    z,t,_ = model.banks(x,a,b,p,l)
    rows = x[1,:,:5]
    r = model.attribution(rows,t)
    e = model.explained(rows,z)
    torch.testing.assert_close(r[:,0,0],r[:,1:,0].sum(1))
    torch.testing.assert_close(e[:,0,1],r[:,0,0])
    torch.testing.assert_close(e[:,4,0]+e[:,5,0],e[:,0,0])
    torch.testing.assert_close(e[:,6,0],torch.zeros_like(e[:,6,0]))
    torch.testing.assert_close((rows@z[6,0].T).softmax(1),(rows@z[6,1].T).softmax(1))



def test_mean_swap_is_rank_one_and_never_changes_centered_logits_itself():
    from tf_sbir import prompt_rank_one as gram
    generator = torch.Generator().manual_seed(42)
    def z(*sizes):
        return torch.randn(*sizes,dtype=torch.float64,generator=generator)
    pre = z(2,13,7)
    post = pre+z(2,1,7)
    pairs = gram.factorizations(pre,post)
    m = gram.controls(pairs)
    torch.testing.assert_close(m["overlap"][0],m["overlap"][7])
    torch.testing.assert_close(m["overlap"][1],m["overlap"][6])
    torch.testing.assert_close(m["overlap"][4],m["overlap"][5])
    x = z(5,7)
    torch.testing.assert_close((x@pre.transpose(1,2)).softmax(2),(x@post.transpose(1,2)).softmax(2))
    assert m["overlap"][0,1]<3.999
