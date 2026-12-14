"""Verify the singleton intervention and the direct residual bookkeeping on a toy transformer."""

from types import SimpleNamespace

import torch

from baselines.text601_k8_sum.native_clip import ResidualAttentionBlock
from tf_sbir.patch_relation_retrieval import PatchRelations, relation_code
from tf_sbir.photo_context_origin import capture, local


@torch.inference_mode()
def test_singleton_matches_masked_attention_and_does_not_read_neighbors():
    torch.manual_seed(42)
    model = ResidualAttentionBlock(16, 4).float().eval()
    x = torch.randn(9, 2, 16)
    z = local(model, x)
    model.attn_mask = torch.full((9, 9), -torch.inf, dtype=x.dtype).fill_diagonal_(0)
    torch.testing.assert_close(z, model(x), atol=1e-6, rtol=1e-6)
    x[1:] = 7*torch.randn_like(x[1:])
    torch.testing.assert_close(z[0], local(model, x)[0])


@torch.inference_mode()
def test_replay_and_writes_reconstruct_all_taps():
    torch.manual_seed(42)
    blocks = [ResidualAttentionBlock(16, 4).float().eval() for _ in range(2)]
    x = torch.randn(17, 3, 16)
    grid = PatchRelations(side=4)
    actual, errors = capture(SimpleNamespace(blocks=blocks), x, grid, depth=2, replay=True)
    assert errors.max() < 1e-6
    writes, shifts, hooks = [], [], []
    for layer in blocks:
        hooks += [layer.attn.register_forward_hook(lambda m, a, o: writes.append(o[0])),
                  layer.mlp.register_forward_hook(lambda m, a, o: shifts.append(o))]
    try:
        output = blocks[1](blocks[0](x))
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(output, x+sum(writes)+sum(shifts))
    for name, expected in (("block2", output), ("direct_mlp", sum(shifts)),
                           ("direct_attention", sum(writes)), ("without_direct_attention", x+sum(shifts)),
                           ("without_direct_mlp", x+sum(writes))):
        z = relation_code(expected[1:].transpose(0, 1), grid)
        torch.testing.assert_close(actual[name], z)


@torch.inference_mode()
def test_two_paths_into_each_original_block_are_separable():
    from tf_sbir.photo_mlp_input import readouts, trace

    torch.manual_seed(42)
    blocks = [ResidualAttentionBlock(16, 4).float().eval() for _ in range(2)]
    x = torch.randn(17, 3, 16)
    grid = PatchRelations(side=4)
    measured, err = trace(SimpleNamespace(blocks=blocks), x, grid, depth=2, replay=True)
    assert err < 1e-5 and len(measured) == 12
    for i, layer in enumerate(blocks, 1):
        y = readouts(layer, x)
        direct = layer.attention(layer.ln_1(x))
        hidden = layer(x)
        torch.testing.assert_close(y["both"], hidden)
        torch.testing.assert_close(y["parallel"]-y["neither"], direct)
        torch.testing.assert_close(y["both"]-y["indirect"], direct)
        torch.testing.assert_close(y["parallel"], x+layer.mlp(layer.ln_2(x))+direct)
        single = layer(x.reshape(1, -1, 16)).reshape_as(x)
        isolated = local(layer, x)
        torch.testing.assert_close(single, isolated)
        own = layer.attention(layer.ln_1(x.reshape(1, -1, 16))).reshape_as(x)
        torch.testing.assert_close(y["local"], single-own+direct)
        shared = direct[1:].mean(0, keepdim=True)
        torch.testing.assert_close(y["mean"], x+direct+layer.mlp(layer.ln_2(x+shared)))
        for k in y:
            expected = relation_code(y[k][1:].transpose(0, 1), grid)
            torch.testing.assert_close(expected, measured[f"{k}{i}"])
        x = hidden


@torch.inference_mode()
def test_mean_controls_are_local_to_one_image_and_intercept_only_the_mlp():
    from tf_sbir.photo_mlp_broadcast import collect, inputs, trace

    torch.manual_seed(42)
    blocks = [ResidualAttentionBlock(16, 4).float().eval() for _ in range(2)]
    reader = SimpleNamespace(blocks=blocks)
    x = torch.randn(17, 3, 16)
    grid = PatchRelations(side=4)
    fixed = collect(reader, torch.randn_like(x), depth=2).mean(1)
    assert fixed.shape == (2, 16)
    outputs, err = trace(reader, x, grid, fixed, depth=2, replay=True)
    assert err.max() < 1e-5 and len(outputs) == 12
    single = trace(reader, x[:, :1], grid, fixed, depth=2)[0]
    for k, z in outputs.items():
        torch.testing.assert_close(z[:1], single[k])
    for i, layer in enumerate(blocks, 1):
        a = layer.attention(layer.ln_1(x))
        m = a[1:].mean(0, keepdim=True)
        u = x[1:]
        ln = layer.ln_2
        v = inputs(ln, u, m, fixed[i-1])
        delta = v["uniform"]-v["parallel"]
        torch.testing.assert_close(delta, delta[:1].expand_as(delta))
        assert layer.mlp(v["uniform"]).sub(layer.mlp(v["parallel"])).std(0).mean() > 1e-5
        for k, d in [("fixed", fixed[i-1]), ("mean", m), ("parallel", 0.)]:
            expected = u+a[1:]+layer.mlp(ln(u+d))
            torch.testing.assert_close(relation_code(expected.transpose(0, 1), grid), outputs[f"{k}{i}"])
        def manual(num, den):
            return (num-num.mean(-1, keepdim=True))*ln.weight*torch.rsqrt(
                den.var(-1, keepdim=True, unbiased=False)+ln.eps)+ln.bias
        torch.testing.assert_close(v["numerator"], manual(u+m, u))
        torch.testing.assert_close(v["denominator"], manual(u, u+m))
        x = layer(x)


@torch.inference_mode()
def test_intervened_state_propagates_and_local_paths_ignore_other_patches():
    from tf_sbir.photo_context_stack import forward, trace, PATHS

    torch.manual_seed(42)
    blocks = [ResidualAttentionBlock(16, 4).float().eval() for _ in range(2)]
    reader = SimpleNamespace(blocks=blocks)
    x, fixed = torch.randn(17, 3, 16), torch.randn(2, 16)
    grid = PatchRelations(side=4)
    outputs, err = trace(reader, x, grid, fixed, depth=2, replay=True)
    assert len(outputs) == 10 and err.max() < 1e-5
    changed = x.clone()
    changed[2:] = torch.randn_like(changed[2:])
    states = dict(zip(PATHS, forward(reader, x, fixed, 2, PATHS), strict=True))
    other = dict(zip(PATHS, forward(reader, changed, fixed, 2, PATHS), strict=True))
    for k in PATHS:
        if k in ("constant", "neither", "only_fixed"):
            torch.testing.assert_close(states[k][1], other[k][1])
        else:
            assert not torch.allclose(states[k][1], other[k][1])
        singleton = forward(reader, x, fixed, 2, [k])[0]
        torch.testing.assert_close(states[k], singleton)
    for i, layer in enumerate(blocks):
        a = layer.attention(layer.ln_1(x))
        x = x+torch.cat((a[:1], a[1:].mean(0, keepdim=True).expand_as(a[1:])))
        x = x+layer.mlp(layer.ln_2(x))
    torch.testing.assert_close(states["broadcast"], x)


@torch.inference_mode()
def test_spatial_intervention_preserves_patch_mean_and_cls_and_replays_endpoints():
    from tf_sbir.spatial_attention_paths import trace, step, PATHS
    from tf_sbir.photo_context_stack import forward

    torch.manual_seed(42)
    blocks = [ResidualAttentionBlock(16, 4).float().eval() for _ in range(2)]
    reader = SimpleNamespace(blocks=blocks)
    x = torch.randn(17, 3, 16)
    grid = PatchRelations(side=4)
    outputs, err = trace(reader, x, grid, depth=2, replay=True)
    assert err < 1e-5
    y = x
    for layer in blocks:
        states = step(layer, (y,)*4)
        a = layer.attention(layer.ln_1(y))
        m = torch.cat([a[:1], a[1:].mean(0, keepdim=True).expand_as(a[1:])])
        for i, (d, v) in enumerate(((a, a), (a, m), (m, a), (m, m))):
            torch.testing.assert_close(states[i], y+d+layer.mlp(layer.ln_2(y+v)))
            torch.testing.assert_close(states[i][0], states[0][0])
        y = states[0]
    names = ("both", "full_mean", "broadcast")
    orig = forward(reader, x, torch.zeros(2, 16), 2, names)
    for k, state in zip((PATHS[0], PATHS[1], PATHS[3]), orig, strict=True):
        torch.testing.assert_close(outputs[k], relation_code(state[1:].transpose(0, 1), grid))
