import torch
from torch import nn

from tf_sbir.patch_energy_allocation import NAMES, moments


@torch.inference_mode()
def test_known_constant_and_detail_energy_concentration():
    c = torch.tensor([[[1., -1., 0., 0.]]], dtype=torch.double).expand(1,4,4)
    u = torch.zeros_like(c)
    u[0, 3, 2:] = torch.tensor([2., -2.])
    p = torch.zeros_like(c)
    out = dict(zip(NAMES, moments(c, u, p, nn.LayerNorm(4, eps=0.)).flatten().tolist(), strict=True))
    assert abs(out["patch_share"]-.8)<1e-12
    assert abs(out["pooled_share"]-.5)<1e-12
    assert abs(out["allocation"]-.3)<1e-12
    assert abs(out["allocation"]-out["covariance_check"])<1e-12
    assert abs(out["post_gain_share"]-.8)<1e-12
    assert out["constant_sites"] == 4 and out["detail_sites"] == 1
    assert abs(out["detail_gain"]-.4)<1e-12
    assert abs(out["constant_gain"]-1.6)<1e-12


@torch.inference_mode()
def test_original_layernorm_with_weights_and_offsets():
    gen = torch.Generator().manual_seed(42)
    c, u, p = [torch.randn(7, 49, 19, generator=gen, dtype=torch.double) for _ in range(3)]
    layer = nn.LayerNorm(19).double()
    layer.weight.copy_(torch.randn(19, generator=gen))
    layer.bias.copy_(torch.randn(19, generator=gen))
    values = moments(c,u,p,layer)
    y = c+u+p
    centered = c-c.mean(2, keepdim=True)
    direct = layer(y)-layer.bias
    portion = centered * layer.weight/(y.var(dim=2, keepdim=True, unbiased=False)+layer.eps).sqrt()
    share = (portion*direct).sum((1,2))/direct.square().sum((1,2))
    torch.testing.assert_close(share, values[:, NAMES.index("post_gain_share")], rtol=0, atol=1e-12)
    torch.testing.assert_close(values[:,0], values[:,2]+values[:,4]+values[:,5], rtol=0, atol=1e-12)
