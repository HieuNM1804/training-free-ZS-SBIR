import torch

from tf_sbir.static_spatial_bias import membership,swap


def test_swap_preserves_conditional_and_replaces_mass_with_matched_control():
    torch.manual_seed(42)
    groups = membership("cpu").double()
    real,random = groups
    assert real.shape==(49,10)
    torch.testing.assert_close(real.sum(0),random.sum(0))
    torch.testing.assert_close(real.sum(1),torch.ones(49,dtype=torch.double))
    assert not torch.equal(real,random)
    weights = torch.randn(2,5,3,49,dtype=torch.double).softmax(-1)
    for g in groups:
        result,mass = swap(weights,g)
        torch.testing.assert_close(result @ g,mass.flip(0))
        torch.testing.assert_close(result/(mass.flip(0) @ g.T),weights/(mass @ g.T))
        torch.testing.assert_close(swap(result,g)[0],weights)
        torch.testing.assert_close(result[:,:1],swap(weights[:,:1],g)[0])
