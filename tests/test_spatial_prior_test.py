import torch

from tf_sbir.spatial_prior_test import membership,differences,replace


def test_relative_log_mass_decomposition_and_zero_prior_endpoints():
    torch.manual_seed(42)
    g = membership("cpu")[0].double()
    x = torch.randn(2,9,4,49,dtype=torch.double)
    d = differences(x,g)
    p = x.softmax(-1)
    weights,stats,err = replace(x,g,d.mean(1))
    assert err<1e-12
    torch.testing.assert_close(weights[:2],p)
    torch.testing.assert_close(weights[2] @ g,p[1] @ g)
    torch.testing.assert_close(weights[3] @ g,p[0] @ g)
    empty,_,_ = replace(x,g,torch.zeros_like(d.mean(1)))
    torch.testing.assert_close(empty[[4,5,6,7,8,9]],weights[[0,2,0,1,3,1]])
    single,aux,_ = replace(x[:,:1],g,d.mean(1))
    torch.testing.assert_close(single[:,0],weights[:,0])
    torch.testing.assert_close(aux,stats[:1])
    torch.testing.assert_close(d,differences(x+torch.randn_like(x[...,:1]),g))
