import torch

from tf_sbir.static_patch_order import variants


def test_patch_permutation_and_logit_scale_are_matched_per_head():
    torch.manual_seed(42)
    a,b = torch.randn(2,8,4,49,dtype=torch.float64)
    p,z = variants(a,b)
    for i,j in ((0,2),(1,3)):
        torch.testing.assert_close(p[i].sort(-1).values,p[j].sort(-1).values)
        torch.testing.assert_close(p[1-i].argsort(-1),p[j].argsort(-1))
        torch.testing.assert_close(p[i].log().std(-1),p[4+i].log().std(-1))
        torch.testing.assert_close(p[1-i].argsort(-1),p[4+i].argsort(-1))
    one,aux = variants(a[:1],b[:1])
    torch.testing.assert_close(one[:,0],p[:,0])
    torch.testing.assert_close(aux[0],z[0])


def test_affine_temperature_change_keeps_order_and_new_scale_recovers_target():
    torch.manual_seed(42)
    x = torch.randn(5,4,49,dtype=torch.double)
    w,z = variants(x,2*x+3)
    torch.testing.assert_close(w[0],w[2])
    torch.testing.assert_close(w[1],w[3])
    torch.testing.assert_close(w[0],w[4])
    torch.testing.assert_close(w[1],w[5])
    torch.testing.assert_close(z[:,:3],torch.ones_like(z[:,:3]))
