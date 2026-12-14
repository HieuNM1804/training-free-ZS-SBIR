from itertools import permutations

import torch
from torch.nn import functional as F

from tf_sbir import conditional_contrast_geometry as model
from tf_sbir.patch_contrast_subspace import energy,photo_factor


def test_exact_permutation_null_and_frobenius_projection():
    torch.manual_seed(42)
    x=photo_factor(torch.randn(3,5,9,dtype=torch.double))
    y=photo_factor(torch.randn(7,5,9,dtype=torch.double))
    field=torch.randn(3,5,dtype=torch.double)
    field=F.normalize(field-field.mean(1,keepdim=True))
    d=F.normalize((field[:,None,:]@x)[:,0])
    q=x.transpose(1,2)@x
    g=y.transpose(1,2)@y
    a,trace,norm=model.coefficients(d,x)
    cov=q.flatten(1)@g.flatten(1).T
    direct=energy(d,y)
    scores=model.read(direct,cov,a,trace)
    proj=d[:,:,None]*d[:,None,:]-a[:,None,None]*q
    torch.testing.assert_close(norm,proj.flatten(1).norm(dim=1))
    torch.testing.assert_close((proj*q).sum((1,2)),torch.zeros_like(a))
    torch.testing.assert_close(scores["projection"],proj.flatten(1)@g.flatten(1).T)
    null=[]
    for perm in permutations(range(5)):
        z=(field[:,None,list(perm)]@x)[:,0]
        null.append(energy(z,y))
    target=torch.stack(null).mean(0)
    # Ratio of means under uniform permutations, not mean of ratios.
    torch.testing.assert_close(scores["trace"],target*(5-1)/trace[:,None])
    torch.testing.assert_close(scores["permutation"],direct-scores["trace"])


def test_symmetric_compression_equals_spatial_operator_product():
    torch.manual_seed(42)
    x=photo_factor(torch.randn(16,13,47))
    y=photo_factor(torch.randn(14,13,47))
    p=torch.triu_indices(47,47)
    vx=model.vectorize(x,*p)
    vy=model.vectorize(y,*p)
    explicit=torch.stack([model.cross(t.expand_as(y),y) for t in x])
    torch.testing.assert_close(vx@vy.T,explicit)
    torch.testing.assert_close(vx.norm(dim=1),torch.ones(len(x)))
