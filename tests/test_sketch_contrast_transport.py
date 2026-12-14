"""Check the direct-write constraint and layer-wise control paths on a toy ViT."""

from types import SimpleNamespace

import torch
from torch import nn

from baselines.text601_k8_sum.native_clip import ResidualAttentionBlock
from tf_sbir.sketch_contrast_transport import axis, paths, project, trace, PATHS
from tf_sbir.patch_relation_retrieval import PatchRelations, relation_code
from tf_sbir.static_patch_read import filters, read


def test_rank_one_projection_is_the_minimal_change_and_preserves_the_mean():
    torch.manual_seed(42)
    r = axis(torch.randn(5, 16, 8), 1e-5)
    a = torch.randn(17, 5, 8)
    order = torch.randperm(16)
    choices = paths(a, r, order)
    assert len(choices) == 7
    torch.testing.assert_close(r.sum(0), torch.zeros_like(r[0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(r.square().sum(0), torch.ones_like(r[0]))
    for d, m in choices.values():
        for x in (d, m):
            torch.testing.assert_close(x[0], a[0])
            torch.testing.assert_close(x[1:].mean(0), a[1:].mean(0))
    d, m = choices["protect"]
    torch.testing.assert_close(m, a)
    torch.testing.assert_close(choices["through"][0], a)
    torch.testing.assert_close(choices["through"][1], d)
    for x in choices["both"]:
        torch.testing.assert_close(x, d)
    torch.testing.assert_close(project(d[1:], r), torch.zeros_like(a[1:]), atol=1e-6, rtol=0)
    torch.testing.assert_close(d+choices["keep"][0], a+choices["shared"][0])
    perm = choices["permuted"][0][1:]
    torch.testing.assert_close(project(perm, r[order]), torch.zeros_like(perm), atol=1e-6, rtol=0)
    noise = torch.randn_like(d[1:])
    free = noise-project(noise, r)
    removed = a[1:]-d[1:]
    torch.testing.assert_close((removed+free).square().sum(0), removed.square().sum(0)+free.square().sum(0))
    u = axis(torch.ones(3, 16, 8), 1e-5)
    assert u.abs().max() == 0


@torch.inference_mode()
def test_intervention_replays_unmodified_read_and_does_not_mix_queries():
    torch.manual_seed(42)
    w = 16
    v = SimpleNamespace(conv1=nn.Conv2d(3, w, 2, stride=2, bias=False),
                        class_embedding=torch.randn(w), positional_embedding=torch.randn(17, w),
                        ln_pre=nn.LayerNorm(w), ln_post=nn.LayerNorm(w), proj=torch.randn(w, 8))
    reader = SimpleNamespace(visual=v, blocks=[ResidualAttentionBlock(w, 4).eval() for _ in range(4)])
    grid, f = PatchRelations(side=4), filters(reader)
    pixels = torch.randn(3, 3, 8, 8)
    all_keys = trace(reader, pixels, f, grid, depth=2)
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    z = v.ln_pre(torch.cat((v.class_embedding.expand(3, 1, -1), raw), 1)+v.positional_embedding).transpose(0, 1)
    native = reader.blocks[1](reader.blocks[0](z))
    torch.testing.assert_close(all_keys["native"][1], relation_code(native[1:].transpose(0, 1), grid))
    torch.testing.assert_close(all_keys["native"][0], read(reader, reader.blocks[2](native)[1:], f))
    for tag in PATHS:
        single = trace(reader, pixels[:1], f, grid, keys=(tag,), depth=2)
        for batch, one in zip(all_keys[tag], single[tag], strict=True):
            torch.testing.assert_close(batch[:1], one)


def test_single_write_reflection_is_an_isometry_and_shrink_matches_dropped_energy():
    from tf_sbir.sketch_contrast_intervention import interventions

    torch.manual_seed(42)
    u = axis(torch.randn(3, 16, 12), 1e-5)
    a, order = torch.randn(16, 3, 12), torch.randperm(16)
    for x in (a, torch.ones_like(a)):
        results, ratio, err = interventions(x, u, order)
        assert err.item() < 1e-5
        assert torch.isfinite(ratio).all()
        for v in results.values():
            torch.testing.assert_close(v.mean(0), x.mean(0))
        for k, v in (("drop", u), ("permuted", u[order])):
            torch.testing.assert_close(project(results[k], v), torch.zeros_like(a), atol=1e-6, rtol=0)
        reflected = results["reflect"].transpose(0, 1)
        orig = x.transpose(0, 1)
        torch.testing.assert_close(reflected.transpose(1, 2) @ reflected, orig.transpose(1, 2) @ orig)
        torch.testing.assert_close(results["drop"].norm(dim=(0, 2)), results["shrink"].norm(dim=(0, 2)))
        torch.testing.assert_close(interventions(results["reflect"], u, order)[0]["reflect"], x)


def test_nearest_fraction_is_feasible_and_attains_the_distance_lower_bound():
    from tf_sbir.sketch_contrast_fraction import transform, decompose, center

    torch.manual_seed(42)
    u = axis(torch.randn(6, 16, 9, dtype=torch.double), 1e-5)
    x, z = torch.randn(2, 16, 6, 9, dtype=torch.double)
    for value in (x, z, z+13*project(x, u), z-project(z, u), torch.ones_like(x)):
        fixed, _ = transform(x, value, u, "fraction")
        upper, _ = transform(x, value, u, "opposite")
        for t in (fixed, upper):
            torch.testing.assert_close(t.mean(0), value.mean(0))
            torch.testing.assert_close(t.mean(2), value.mean(2))
        _, _, a, b = decompose(x, u)
        _, _, d, t = decompose(value, u)
        _, _, f, g = decompose(fixed, u)
        _, _, p, q = decompose(upper, u)
        assert (f*b >= g*a-1e-8).all() and (p*b <= q*a+1e-8).all()
        distance = (a*t-b*d).clamp_min(0)/torch.hypot(a, b)
        torch.testing.assert_close((fixed-value).norm(dim=(0, 2), keepdim=True), distance)
        torch.testing.assert_close(transform(x, fixed, u, "fraction")[0], fixed)
        if value is x:
            torch.testing.assert_close(fixed, x)
    out, _ = transform(x, z, u, "direction")
    _, _, d, t = decompose(z, u)
    _, _, p, q = decompose(out, u)
    torch.testing.assert_close(d, p)
    torch.testing.assert_close(t, q)
    torch.testing.assert_close(center(out)-project(center(out), u), center(z)-project(center(z), u))


def test_fraction_of_spatial_energy_and_attention_factorial():
    from tf_sbir.contrast_energy import fraction
    from tf_sbir.sketch_contrast_readout import decompose

    torch.manual_seed(42)
    u = axis(torch.randn(5, 16, 8), 1e-5)
    layer = torch.randn(16, 5, 8)
    assert (fraction(layer, u) < 1).all()
    torch.testing.assert_close(fraction(layer, u), fraction(layer+torch.randn(1, 5, 8), u))
    torch.testing.assert_close(fraction(project(layer, u), u), torch.ones(5))
    order = torch.randperm(16)
    weights = torch.randn(5, 4, 16).softmax(-1)
    native, mean, only, remove, reflected, permuted, wrong = decompose(weights, u, order)
    for x in (native, mean, only, remove, reflected, permuted, wrong):
        torch.testing.assert_close(x.sum(-1), torch.ones(5, 4))
    torch.testing.assert_close(native, weights)
    torch.testing.assert_close(only+remove, weights+mean)
    torch.testing.assert_close(wrong+permuted, weights+mean)
    torch.testing.assert_close(native@native.transpose(-1, -2), reflected@reflected.transpose(-1, -2))
    torch.testing.assert_close(decompose(reflected, u, order)[4], native)
    torch.testing.assert_close(((only-mean)*(remove-mean)).sum(-1), torch.zeros(5, 4))


def test_channel_rotation_preserves_all_pairwise_inner_products_and_matched_distance():
    from tf_sbir.sketch_gram_intervention import intervention

    torch.manual_seed(42)
    u = axis(torch.randn(3, 16, 40, dtype=torch.double), 1e-5)
    x = torch.randn(3, 17, 40, dtype=torch.double)
    variants, perturbation, errors = intervention(x, u, torch.randperm(16))
    assert errors.max() < 1e-10
    torch.testing.assert_close(variants[:, :, 0], x[None, :, 0].expand_as(variants[:, :, 0]))
    for v in variants:
        torch.testing.assert_close(v @ v.transpose(1, 2), x @ x.transpose(1, 2))
        torch.testing.assert_close(v.mean(1), x.mean(1))
        torch.testing.assert_close(v.mean(2), x.mean(2))
    for first, second in ((3, 4), (5, 6)):
        torch.testing.assert_close(perturbation[:, first, 0], perturbation[:, second, 0])
        assert perturbation[:, first, 1].min() > 1e-3
        assert perturbation[:, second, 1].max() < 1e-10


def test_logit_exchange_is_additive_orthogonal_and_invariant_to_softmax_gauge():
    from tf_sbir.sketch_contrast_transfer import exchange

    torch.manual_seed(42)
    u = axis(torch.randn(3, 16, 40), 1e-5)
    x, y = torch.randn(2, 3, 5, 16)
    order = torch.randperm(16)
    all_logits, mass = exchange(x, y, u, order)
    assert mass.shape == (3, 5, 2) and mass.min() >= 0 and mass.max() <= 1
    l, b, primary, residual, wrong, other = all_logits
    torch.testing.assert_close(l+b, primary+residual)
    torch.testing.assert_close(l+b, wrong+other)
    torch.testing.assert_close(((primary-b)*(residual-b)).sum(-1), torch.zeros(3, 5))
    shifted, fraction = exchange(x+torch.randn(3, 5, 1), y+torch.randn(3, 5, 1), u, order)
    torch.testing.assert_close(fraction, mass)
    torch.testing.assert_close(shifted.softmax(-1), all_logits.softmax(-1))
