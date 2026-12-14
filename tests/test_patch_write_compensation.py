import torch
from torch.nn import functional as F

from tf_sbir.patch_write_compensation import attribute, mixed


def test_raw_factorial_decomposition_and_order_of_denominator_changes():
    torch.manual_seed(42)
    post = torch.nn.LayerNorm(19).double()
    with torch.no_grad():
        post.weight.normal_()
        post.bias.normal_()
    h = torch.randn(2, 2, 5, 19, dtype=torch.double)
    f = torch.randn_like(h)
    w = torch.randn(19, 7, dtype=torch.double)
    res = attribute(h, f, post, w)
    raw = post(h+f) @ w
    actual = F.normalize(raw, dim=-1)
    torch.testing.assert_close(mixed(actual), res[:,4])
    torch.testing.assert_close(res[:,:4].sum(1), res[:,4])
    torch.testing.assert_close(actual[1,1], res[:,5])
    torch.testing.assert_close(res[:,6:].sum(1) - res[:,4], actual[1,1])
    # Independent re-evaluation of both orders with the opposite factor held fixed.
    sd = ((h+f).var(-1,unbiased=False,keepdim=True)+post.eps).sqrt()
    n = raw.norm(dim=-1,keepdim=True)
    def release(i,j):
        v = (h+f-(h+f).mean(-1,keepdim=True))/(sd if i else sd[1,1])
        z = (v*post.weight+post.bias) @ w / (n if j else n[1,1])
        return mixed(z)
    torch.testing.assert_close(release(False,False),res[:,0]+res[:,1])
    torch.testing.assert_close(res[:,2],(release(True,False)-release(False,False)+
                                        release(True,True)-release(False,True))/2)


def test_direct_terms_vanish_for_additive_writes_before_normalization():
    torch.manual_seed(42)
    post = torch.nn.LayerNorm(9).double()
    a,b,c,d = torch.randn(4,2,3,9,dtype=torch.double)
    h = a[:,None]+b[None]
    f = c[:,None]+d[None]
    parts = attribute(h,f,post,torch.randn(9,5,dtype=torch.double))
    assert parts[:,:2].abs().max()<1e-12 and parts[:,4].abs().mean()>.01
    torch.testing.assert_close(parts[:,2]+parts[:,3],parts[:,4])
