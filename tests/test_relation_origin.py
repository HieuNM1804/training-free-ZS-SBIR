from types import SimpleNamespace

import torch
from torch.nn import functional as F

from baselines.text601_k8_sum.native_clip import VisionTransformer
from tf_sbir.patch_relation_geometry import PatchRelations
from tf_sbir import relation_origin as method
from experiments.relation_origin.study import contrasts, rows


@torch.inference_mode()
def test_spectrum_and_scalar_limit():
    torch.manual_seed(42)
    grid = PatchRelations(side=4)
    field = torch.randn(3, 16, dtype=torch.double)
    z = field[:, :, None]*torch.randn(3, 1, 15, dtype=torch.double)
    leading, tail, share, err = method.spectrum(method.gram(z), grid)
    assert err.max() < 1e-12
    torch.testing.assert_close(share, torch.ones_like(share))
    target = method.scalar_code(field, grid)
    torch.testing.assert_close(target, method.scalar_code(-2*field+7, grid))
    torch.testing.assert_close(leading, target)
    torch.testing.assert_close(leading, grid.descriptors(z)["joint"])
    proxy, rest = method.partial(leading, target)
    torch.testing.assert_close(rest, torch.zeros_like(rest), atol=1e-7, rtol=0)
    assert torch.isfinite(tail).all()


@torch.inference_mode()
def test_original_path_including_affine_ln_is_batch_independent():
    torch.manual_seed(42)
    v = VisionTransformer(32, 8, 48, 12, 4, 16).float().eval()
    grid = PatchRelations(side=4)
    reader = SimpleNamespace(visual=v, blocks=v.transformer.resblocks)
    saved = []
    hook = reader.blocks[7].register_forward_hook(lambda m, t, o: saved.append(o[1:].transpose(0, 1)))
    x = torch.rand(5, 3, 32, 32)
    v(x)
    hook.remove()
    out, fraction, error = method.trace(reader, x, grid)
    assert error.max() < 1e-12 and (fraction > 0).all() and (fraction < 1).all()
    torch.testing.assert_close(out["layer08"], grid.descriptors(saved[0])["joint"])
    solo = method.trace(reader, x[3:4], grid)[0]
    assert len(out) == 23
    for name in out:
        torch.testing.assert_close(out[name][3:4], solo[name], atol=1e-5, rtol=1e-5)


def test_four_margin_terms_and_duplicates():
    torch.manual_seed(5)
    x = F.normalize(torch.randn(10, 21))
    x[4] = x[3]
    labels = torch.tensor([0,1,1])
    gallery = torch.tensor([0,0,0,1,1,0,1])
    src = torch.tensor([0,4,6])
    x[0] = x[3]
    score = x[:3] @ x[3:].T
    obs = rows(score, src, labels, gallery)
    assert obs[0,4] == obs[0,5] == 1.5
    ref = torch.stack([obs[:,0]-obs[:,1], obs[:,1]-obs[:,2]], 1)
    a, b = method.partial(x, torch.randn_like(x))
    assert (a*b).sum(1).abs().max() < 1e-7
    torch.testing.assert_close(x, a+b)
    terms = sum(contrasts(u[:3],v[3:],src,labels,gallery) for u in [a,b] for v in [a,b])
    torch.testing.assert_close(terms.float(), ref)
