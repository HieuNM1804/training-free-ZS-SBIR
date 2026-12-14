import torch
from torch import nn

from baselines.text601_k8_sum.native_clip import VisionTransformer
from tf_sbir.patch_input_domain import METRICS, SENSORY, split_filters, trace


@torch.inference_mode()
def test_exact_attention_ledger_including_nonzero_bias_and_two_normalizations():
    torch.manual_seed(7)
    v = VisionTransformer(32, 8, 48, 2, 4, 16).double().eval()
    for layer in (v.ln_pre, v.transformer.resblocks[0].ln_1):
        nn.init.uniform_(layer.weight, .2, 1.8)
        nn.init.uniform_(layer.bias, -.2, .2)
    nn.init.uniform_(v.transformer.resblocks[0].attn.in_proj_bias, -.1, .1)
    # Native LayerNorm uses fp32. Use the fp32 execution path of the checkpoint.
    v = v.float()
    x = torch.rand(6, 3, 32, 32)
    stats, s, errors, _ = trace(v, x)
    assert errors.max() < 1e-5
    assert stats.shape == (6, 4, len(METRICS))
    assert s.shape == (6, len(SENSORY))
    torch.testing.assert_close(s[:, -3:].sum(1), torch.ones(6))
    torch.testing.assert_close(stats[:, :, 1].sigmoid(), stats[:, :, 0])
    assert (stats[:, :, 2] > -1e-6).all()
    solo = trace(v, x[1:2])
    torch.testing.assert_close(solo[0], stats[1:2], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_spatial_filter_constant_response_respects_each_input_channel():
    torch.manual_seed(42)
    v = VisionTransformer(32, 8, 48, 2, 4, 16).double().eval()
    x = torch.randn(2, 3, 4, 4, dtype=torch.double).repeat_interleave(8, 2).repeat_interleave(8, 3)
    dc, detail, pos, full = split_filters(v, x)
    torch.testing.assert_close(dc, full, rtol=0, atol=1e-12)
    assert detail.abs().max() < 1e-12
    assert pos.shape == dc.shape
    u = torch.randn_like(x)
    patches = u.reshape(2, 3, 4, 8, 4, 8)
    local = (patches-patches.mean((3, 5), keepdim=True)).reshape_as(u)
    other, _, _, _ = split_filters(v, x+local)
    torch.testing.assert_close(other, dc, atol=1e-12, rtol=0.)
