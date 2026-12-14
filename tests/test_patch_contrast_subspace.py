import torch
from torch.nn import functional as F

from tf_sbir import patch_contrast_subspace as method
from tf_sbir import contrast_reference as reference


def test_photo_operator_has_unit_frobenius_norm_and_respects_permutations():
    torch.manual_seed(42)
    x=torch.randn(7,16,23,dtype=torch.double)
    query=F.normalize(torch.randn(4,23,dtype=torch.double))
    y=method.photo_factor(x)
    m=y.transpose(1,2)@y
    torch.testing.assert_close(m.flatten(1).norm(dim=1),torch.ones(7,dtype=torch.double))
    expected=torch.einsum("nd,bde,ne->nb",query,m,query)
    scores=method.energy(query,y)
    torch.testing.assert_close(expected,scores)
    torch.testing.assert_close(method.energy(-query,y[:,torch.randperm(16)]),scores)
    shifted=x+torch.randn(7,1,23,dtype=x.dtype)+torch.randn(7,16,1,dtype=x.dtype)
    torch.testing.assert_close(method.energy(query,method.photo_factor(shifted)),scores)
    torch.testing.assert_close(scores[:1,:2],method.energy(query[:1],method.photo_factor(x[:2])))


def test_sketch_direction_changes_sign_with_the_field_but_projection_is_identical():
    torch.manual_seed(42)
    x=torch.randn(5,16,23)
    field=torch.randn(5,16)
    order=torch.randperm(16)
    q=method.directions(x,field,order)
    flipped=method.directions(x,3.-2*field,order)
    torch.testing.assert_close(q["contrast"],-flipped["contrast"])
    shifted=x[:,order]
    aligned=method.directions(shifted,field[:,order],order)
    torch.testing.assert_close(q["contrast"],aligned["contrast"])
    assert not torch.allclose(q["contrast"],q["misregistered"])
    torch.testing.assert_close(method.energy(q["contrast"],method.photo_factor(x)),
                               method.energy(aligned["contrast"],method.photo_factor(shifted)))


def test_operator_is_average_of_all_fixed_scores_and_preserves_copy_weight():
    torch.manual_seed(6)
    x=F.normalize(torch.randn(14,175))
    x[0]=x[2]
    y=method.photo_factor(torch.randn(9,12,175))
    ref=reference.templates(dict(contrast=x,pc1=x,misregistered=x))
    expected=method.energy(x,y)
    actual=reference.offset(y,ref["seen"],block=3)
    torch.testing.assert_close(expected.mean(0),actual)
    torch.testing.assert_close(reference.offset(y,ref["even"]+ref["odd"]),2*actual)
    torch.testing.assert_close(reference.offset(y[:1],ref["seen"]),actual[:1])
    torch.testing.assert_close(reference.offset(y,ref["isotropic"]),y.square().sum((1,2))/174)
    # A fixed photo-specific shift cancels in the two-query contrast.
    centered=expected-actual
    torch.testing.assert_close(centered[1]-centered[2],expected[1]-expected[2])
