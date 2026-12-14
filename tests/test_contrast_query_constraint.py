import torch
from torch.nn import functional as F

from tf_sbir.contrast_query_constraint import correct, routes


def fixture():
    torch.manual_seed(42)
    keys = torch.randn(5, 3, 11, 4, dtype=torch.double)
    w = torch.randn(3, 4, 12, dtype=torch.double)
    b = torch.randn(3, 4, dtype=torch.double)
    shift = torch.randn(5, 12, dtype=torch.double)
    current = torch.randn_like(shift)
    u = torch.randn(5, 11, dtype=torch.double)
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    return keys, w, b, shift+current, current, u, torch.randperm(11)


def test_minimality_and_constant_key_bias():
    keys, w, _, start, end, u, _ = fixture()
    delta = start-end
    for basis in (u, u*0.):
        move, a = correct(keys, w, delta, basis)
        alternative = torch.randn_like(delta)
        null = alternative-correct(keys, w, alternative, basis)[0]
        torch.testing.assert_close(a @ move[:, :, None], a @ delta[:, :, None])
        torch.testing.assert_close((null+move).square().sum(-1), null.square().sum(-1)+move.square().sum(-1))
        biased = keys+torch.randn(1, 3, 1, 4)
        torch.testing.assert_close(correct(biased, w, delta, basis)[0], move)
    assert move.abs().max() == 0


def test_log_probability_identity_and_batch_invariance():
    keys, w, b, start, end, u, order = fixture()
    keys[:, 1] = keys[:, 2]
    w[1] = w[2]
    weights, meta, err = routes(keys, w, b, start, end, u, order)
    assert err.max() < 1e-9
    assert (meta[:, -1] == 2).all()
    torch.testing.assert_close(meta[:, 0], meta[:, 4])
    torch.testing.assert_close(meta[:, 0].square()+meta[:, 1].square(), meta[:, 2].square())
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    solo = routes(keys[:1], w, b, start[:1], end[:1], u[:1], order)[0]
    torch.testing.assert_close(weights[:, :1], solo)
    s = (weights.double().log()*u[None, :, None]).sum(-1)
    for i, j in ((0, 2), (0, 6), (1, 3), (1, 5)):
        torch.testing.assert_close(s[i], s[j], rtol=1e-6, atol=1e-6)


def test_zero_contrast_is_a_no_op():
    keys, w, b, start, end, u, order = fixture()
    rows, meta, err = routes(keys, w, b, start, end, u*0., order)
    assert err.max() < 1e-9 and meta[:, 0].max() == 0
    for idx in (2, 4, 5, 6):
        torch.testing.assert_close(rows[idx], rows[1])


def test_equal_rank_spectrum_reproduces_projection_and_ignores_key_bias():
    from tf_sbir.contrast_query_spectrum import routes as spectral

    keys, w, b, start, end, u, order = fixture()
    patches = torch.randn(5, 11, 12)
    known, _, _ = routes(keys, w, b, start, end, u, order)
    weights, diagnostics, err = spectral(keys, w, b, patches, start, end, u, order)
    assert err.max() < 1e-9 and (diagnostics[:, :, 4] == 3).all()
    torch.testing.assert_close(weights[:4], known[[0, 1, 2, 4]])
    varied = keys+torch.randn(1, 3, 1, 4)
    weights2, diag2, _ = spectral(varied, w, b, patches, start, end, u, order)
    torch.testing.assert_close(weights2, weights)
    torch.testing.assert_close(diag2, diagnostics)


def test_spatial_sign_null_has_known_rank_one_two_and_isotropic_limits():
    from tf_sbir.contrast_direction_law import angular

    eig = torch.tensor([[1., 0., 0.], [.8, .2, 0.], [1/3]*3], dtype=torch.double)
    expected = torch.tensor([[1., 0., 0.], [2/3, 1/3, 0.], [1/3]*3], dtype=torch.double)
    torch.testing.assert_close(angular(eig), expected, rtol=1e-10, atol=1e-10)


def test_angular_average_agrees_with_independent_spherical_samples():
    from tf_sbir.contrast_direction_law import analyze

    torch.manual_seed(42)
    keys, w, _, start, end, u, _ = fixture()
    patches, gain = torch.randn(5, 11, 12, dtype=torch.double), torch.randn(12, dtype=torch.double)
    rows, err = analyze(u, patches, keys, w, gain, start-end, True)
    assert err.max() < 1e-6 and rows.shape == (5, 9)
    ck = keys-keys.mean(-2, keepdim=True)
    op = ck @ w
    scaled = op*gain
    scaled = scaled-scaled.mean(-1, keepdim=True)
    expected = []
    for i, x in enumerate((patches[:, None]-patches[:, None].mean(2, keepdim=True), ck, op, scaled)):
        draw = torch.randn(x.shape[-1], 30000, dtype=torch.double)
        y = F.normalize(x @ draw, dim=2)
        expected.append((y*u[:, None, :, None]).sum(2).square().mean((1, 2)))
        ratio = (x*u[:, None, :, None]).sum(2).square().sum(2)/x.square().sum((2, 3))
        torch.testing.assert_close(rows[:, 5+i], ratio.mean(1))
    torch.testing.assert_close(rows[:, :4], torch.stack(expected, 1), atol=.005, rtol=0)
    same = analyze(u[:1], patches[:1], keys[:1], w, gain, start[:1]-end[:1])[0]
    torch.testing.assert_close(rows[:1], same)


def test_equal_angle_preserves_signed_projection_and_norm():
    from tf_sbir.contrast_query_residual import factor

    torch.manual_seed(42)
    for shape in ((5, 11), (5, 3, 12), (2, 5, 3, 12)):
        u, pc, swap = torch.randn((3, *shape), dtype=torch.double)
        for other in (swap, torch.zeros_like(u)):
            flip, null, rest, err = factor(u, pc, other)
            assert err < 1e-10
            for v in (flip, null):
                torch.testing.assert_close(v.norm(dim=-1), u.norm(dim=-1))
                torch.testing.assert_close((v*pc).sum(-1), (u*pc).sum(-1))
            torch.testing.assert_close((rest*pc).sum(-1), torch.zeros_like(pc[..., 0]))
            torch.testing.assert_close(flip+2*rest, u)


def test_equal_angle_controls_replicate_input_and_patch_pc():
    from tf_sbir.contrast_query_residual import routes as residual
    from tf_sbir.contrast_query_spectrum import routes as spectral

    k, w, b, start, end, u, order = fixture()
    patches = torch.randn(5, 11, 12)
    weights, diagnostics, err = residual(k, w, b, patches, start, end, u, order)
    known, ref, _ = spectral(k, w, b, patches, start, end, u, order)
    assert err.max() < 1e-9 and (diagnostics[:, :, 4] == 3).all()
    torch.testing.assert_close(weights[:4], known[[0, 1, 2, 5]])
    torch.testing.assert_close(diagnostics[:, :2], ref[:, [0, 3]])
    solo = residual(k[:1], w, b, patches[:1], start[:1], end[:1], u[:1], order)[0]
    torch.testing.assert_close(weights[:, :1], solo)


def test_reference_averages_per_direction_preserving_head_units():
    from tf_sbir.contrast_reference_direction import fraction

    k, w, _, start, end, u, _ = fixture()
    center = k-k.mean(2, keepdim=True)
    project = lambda c: torch.einsum("hrd,nd->nhr", w, c)
    c, d = project(start), project(end)
    bank = torch.randn(13, 3, 4, dtype=k.dtype)
    full = fraction(k, u, c, d, bank, chunk=7)
    torch.testing.assert_close(full[:1], fraction(k[:1], u[:1], c[:1], d[:1], bank.flip(0), chunk=3))
    torch.testing.assert_close(full, fraction(k+1., -u, c, d, bank))
    def direct(y):
        z = F.normalize(torch.einsum("nhpr,nhr->nhp", center, y), dim=2)
        return (z*u[:, None]).sum(2).square().mean(1)
    expected = torch.stack([direct(row.expand_as(c)) for row in bank])
    torch.testing.assert_close(full[:, 0], direct(c-d))
    torch.testing.assert_close(full[:, 1], expected.mean(0))
    torch.testing.assert_close(full[:, 2], direct(bank.mean(0).expand_as(c)))
    torch.testing.assert_close(full[:, 7], (expected < full[:, 0]).double().mean(0))


def test_reference_and_spatial_logit_factors_are_exact_and_independent():
    from tf_sbir.contrast_query_factors import factor

    k, w, b, start, end, u, _ = fixture()
    project = lambda c: torch.einsum("hrd,nd->nhr", w, c)+b
    initial, current = project(start), project(end)
    shift = (initial-current).mean(0)
    out, power, err = factor(k, u, current, initial, shift)
    assert err.max() < 1e-10 and out.shape == (16, 5, 3, 11)
    torch.testing.assert_close(power.sum(1), torch.ones_like(power[:, 0]))
    null, _, _ = factor(k, -u, current, initial, shift*0)
    torch.testing.assert_close(null[[0, 10, 5, 15]], out[[0, 10, 5, 15]])
    torch.testing.assert_close(null[12], out[0])
    torch.testing.assert_close(out[:, :1], factor(k[:1], u[:1], current[:1], initial[:1], shift)[0])
