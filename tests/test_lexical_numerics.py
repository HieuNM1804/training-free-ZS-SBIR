import torch
from torch.nn import functional as F

from tf_sbir.local_agreement_retrieval import local_agreement
from tf_sbir.stable_lexical import log_agreement


def test_extreme_separation_underflow_is_real_but_recoverable_in_log_space():
    # Separate synthetic distributions intentionally stress the normalization floor.
    u = torch.tensor([[1.,0.]])
    v = -u
    prior = torch.full((1,2),.5)
    mass = torch.tensor([[.5,.5]])
    args = (u,v,prior,mass,torch.ones(1,1),torch.ones(1,2,2),torch.cat((u,v)))
    assert local_agreement(*args).sum()<.01
    robust = log_agreement(*args)
    torch.testing.assert_close(robust,torch.tensor([[0.,1.]]))


def test_log_space_matches_original_in_normal_range_and_ignores_zero_mass():
    torch.manual_seed(42)
    u = F.normalize(torch.randn(8,64))
    v = F.normalize(u+.01*torch.randn_like(u))
    p = torch.rand(8,32).softmax(-1)
    weight = torch.rand(8,12)
    weight[:,0] = 0
    args = (u,v,p,F.normalize(weight,p=1),torch.ones(8,1),torch.randn(8,12,64),
            F.normalize(torch.randn(32,64)))
    robust = log_agreement(*args)
    torch.testing.assert_close(robust.sum(1),torch.ones(8))
    torch.testing.assert_close(robust,local_agreement(*args))
