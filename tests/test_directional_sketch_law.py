import numpy as np
import torch

from tf_sbir import directional_sketch_law as law
from tf_sbir.directional_quadrature import refined
from tf_sbir.patch_relation_geometry import PatchRelations
from tf_sbir.relation_origin import scalar_code


def test_score_is_query_scaled_cosine_and_is_invariant_to_sign_and_units():
    torch.manual_seed(3)
    grid=PatchRelations(side=4)
    b=law.helmert(16,"cpu")
    torch.testing.assert_close(b.T@b,torch.eye(15,dtype=b.dtype))
    torch.testing.assert_close(b.T@torch.ones(16,dtype=b.dtype),torch.zeros(15,dtype=b.dtype))
    y=grid.descriptors(torch.randn(10,16,11))["joint"]
    f=torch.randn(8,16,dtype=torch.double)
    u=law.contrast(f,b)@b.T
    edges=u[:,grid.left]*u[:,grid.right]
    edges-=edges@grid.site@grid.site.T
    edges-=edges@grid.partial@grid.partial.T
    (stat,logprob),replay=law.ray_score(f,y,grid,"residual")
    assert replay<1e-12
    cosine=scalar_code(f,grid).double()@y.double().T
    torch.testing.assert_close(stat,(15*17)**.5*edges.norm(dim=1,keepdim=True)*cosine,atol=2e-6,rtol=0)
    (a,c),_=law.ray_score(15.-3*f,y,grid,"residual")
    torch.testing.assert_close(stat,a)
    torch.testing.assert_close(logprob,c)


def test_quadrature_equals_analytic_uniform_case_and_dense_low_dimensional_integral():
    torch.manual_seed(42)
    basis=torch.eye(2,dtype=torch.double)[None]
    lam=torch.tensor([[-1.,1.]],dtype=torch.double)
    u=torch.tensor([[.6,.8],[.8,.6]],dtype=torch.double)
    density,=refined(u,lam,basis,(64,))
    # In 2D the ratio of angular to uniform density is sqrt(1-t^2) /
    # (1 + t (x^2-y^2)). This separate reference integrates over theta.
    v,w=np.polynomial.legendre.leggauss(128)
    theta=(v+1)*(np.pi/4)
    expected=[]
    for x,y in u.numpy():
        mass=(np.pi/4)*np.sum(w*np.cos(theta)**2/(1+np.sin(theta)*(x*x-y*y)))
        expected.append(np.log(mass))
    np.testing.assert_allclose(density[:,0].numpy(),expected,rtol=0,atol=1e-10)
    flat,=refined(u,torch.zeros_like(lam),basis,(32,))
    torch.testing.assert_close(flat,torch.zeros_like(flat))
    (stat,raw)=law.conditional_scores(u,torch.zeros_like(lam),basis)
    torch.testing.assert_close(stat,torch.zeros_like(stat))
    torch.testing.assert_close(raw,torch.zeros_like(raw))
