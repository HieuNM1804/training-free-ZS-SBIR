"""Verify the angular control, degenerate case and the two ranking identities."""

import torch
from torch.nn import functional as F

from tf_sbir import conditional_spatial_axis as model


def test_complete_triad_and_zero_map():
    basis = torch.eye(3)[None]
    profile = torch.cat([basis, torch.zeros(1,3,1)],dim=2)
    moment,e = model.angular(torch.tensor([[1.,0.,0.],[0.,0.,0.]]),basis,profile)
    torch.testing.assert_close(e,torch.tensor([[1.,0.]]))
    torch.testing.assert_close(moment,torch.tensor([[[1.,-.5,-.5,0.],[0.,0.,0.,0.]]]))
    torch.testing.assert_close(moment.sum(-1),torch.zeros_like(e))


def test_change_of_basis_and_direction_reversal():
    g = torch.Generator().manual_seed(42)
    def rand(*sizes):
        return torch.randn(*sizes, generator=g, dtype=torch.float64)
    s = F.normalize(rand(6,49))
    b = torch.linalg.qr(rand(5,49,3)).Q
    v = F.normalize(rand(5,3,10),dim=1)
    r = torch.linalg.qr(rand(5,3,3)).Q
    t,e = model.angular(s,b,v)
    t2,e2 = model.angular(s,b@r,-r.transpose(1,2)@v)
    torch.testing.assert_close(t,t2)
    torch.testing.assert_close(e,e2)
    assert ((t>=-e[:,:,None]/2)&(t<=e[:,:,None])).all()
    p,y,geom = rand(6,10).softmax(1), rand(5,10).softmax(1), rand(6,5)
    z = model.scores(p,y,geom,t,e,torch.arange(10),e.T)
    torch.testing.assert_close(z["shuffled"],z["axis"])
    torch.testing.assert_close(z["ring"],z["own"])
    torch.testing.assert_close(z["axis"]+z["axis_reversed"],2*z["own"])
    torch.testing.assert_close(z["axis"]-z["own"],1.5*(z["along"]-z["isotropic"]))
    projected = ((b@v).transpose(1,2)@s.T).square().permute(2,0,1)
    expected = ((p[:,None]*y[None])*(1+projected)).sum(2)*geom
    torch.testing.assert_close(z["along"],expected)
    assert ((z["axis"]*geom)>=0).all()


def test_photo_contest_matches_two_draws_and_permutation_moments():
    from itertools import permutations
    from tf_sbir.spatial_word_vote import select, moments
    p = torch.tensor([[.05,.7,.2,.05]],dtype=torch.float64)
    y = torch.tensor([[.6,.2,.1,.1]],dtype=torch.float64)
    power = torch.tensor([[.1,.0,.7,.3]],dtype=torch.float64)
    updated = select(y,power)
    reference = torch.zeros_like(y)
    for i in range(4):
        for j in range(4):
            chance = .5*(1+power[0,i]-power[0,j])
            reference[0,i] += y[0,i]*y[0,j]*chance
            reference[0,j] += y[0,i]*y[0,j]*(1-chance)
    torch.testing.assert_close(reference,updated)
    assert updated.min()>=0
    torch.testing.assert_close(updated.sum(),y.sum())
    shifts = torch.stack([(p*(select(y,power[:,list(order)])-y)).sum() for order in permutations(range(4))])
    audit = moments(p,y,power)
    torch.testing.assert_close(shifts[0],audit[0,0])
    torch.testing.assert_close(shifts.mean(),torch.tensor(0.,dtype=y.dtype))
    torch.testing.assert_close(shifts.var(correction=0),audit[0,1])
    one = torch.tensor([[0.,0.,1.,0.]],dtype=torch.float64)
    torch.testing.assert_close(one,select(one,power))
    torch.testing.assert_close(select(y,power*0+.7),y)


def test_analytic_noncentral_null_matches_special_cases():
    from tf_sbir.spatial_axis_null import gaussian_second
    from tf_sbir.contrast_direction_law import angular
    eig = torch.tensor([[.8,.16,.04],[1/3,1/3,1/3]],dtype=torch.float64)
    cov = torch.diag_embed(eig)
    center = gaussian_second(cov,torch.zeros_like(eig))
    torch.testing.assert_close(center,torch.diag_embed(angular(eig)))
    torch.testing.assert_close(center[1],torch.eye(3,dtype=eig.dtype)/3)
    shift = torch.tensor([[1.,1.,1.],[0.,-1.,.2]],dtype=eig.dtype)
    fixed = gaussian_second(cov*0,shift,128)
    unit = F.normalize(shift,dim=1)
    torch.testing.assert_close(fixed,unit[:,:,None]*unit[:,None,:])
    moved = gaussian_second(cov,shift)
    torch.testing.assert_close(moved,gaussian_second(4*cov,-2*shift))
    torch.testing.assert_close(moved.diagonal(dim1=1,dim2=2).sum(1),torch.ones(2,dtype=eig.dtype))
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(150000,2,3,dtype=eig.dtype,generator=rng)*eig.sqrt()+shift
    x = F.normalize(x,dim=2)
    empirical = torch.einsum("sbi,sbj->bij",x,x)/len(x)
    torch.testing.assert_close(moved,empirical,atol=.003,rtol=0.)
