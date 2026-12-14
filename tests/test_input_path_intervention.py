from types import SimpleNamespace

import torch
from torch import nn

from baselines.text601_k8_sum.native_clip import VisionTransformer
from tf_sbir.input_path_intervention import updates, finish


@torch.inference_mode()
def test_direct_paths_and_first_layer_replay_without_pixel_changes():
    torch.manual_seed(42)
    v = VisionTransformer(32, 8, 48, 2, 4, 16).eval().requires_grad_(False)
    nn.init.normal_(v.transformer.resblocks[0].attn.in_proj_bias, 0., .1)
    reader = SimpleNamespace(visual=v, blocks=list(v.transformer.resblocks.children()))
    t = torch.randn(3, 3, 32, 32)
    saved = t.clone()
    cases, check = updates(v, t)
    assert float(check.max()) < 1e-5
    base = cases["original"]
    expected = torch.nn.functional.normalize(v(t), dim=1)
    torch.testing.assert_close(finish(reader, base), expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(t, saved, rtol=0, atol=0)
    torch.testing.assert_close(cases["common"] + cases["select"] - base, cases["all"])
    torch.testing.assert_close(cases["cls"] + cases["patch"] - base, cases["all"])
    torch.testing.assert_close(cases["cls"][:, 1:], base[:, 1:])
    torch.testing.assert_close(cases["keys"][:, 1:], base[:, 1:])
    torch.testing.assert_close(cases["patch"][:, 0], base[:, 0])
    for key in ("detail", "null"):
        torch.testing.assert_close((cases[key]-base).norm(dim=2), (cases["all"]-base).norm(dim=2))
    copies, _ = updates(v, t[[2, 0, 0]])
    for name, value in cases.items():
        torch.testing.assert_close(value[[2, 0, 0]], copies[name])
