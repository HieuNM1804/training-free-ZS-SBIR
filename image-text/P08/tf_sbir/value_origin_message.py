"""Restore a complete attention update without changing the fixed query or patch table."""

import torch
from torch.nn import functional as F

from tf_sbir.value_origin_invariance import features, read

ORIGINS = ("original", "folded", "mirror", "quotient", "complete")


def project(pooled, o, gain, proj):
    channel = F.linear(pooled, o[0], o[1])
    return ((channel-channel.mean(-1, keepdim=True))*gain) @ proj


def verify(z, weights, beta, wv, bv, out, bo, gain, proj):
    """Use the complete value affine map before summing, including two equivalent origins."""
    z, weights, beta, wv, bv, out, bo, gain, proj = (
        p.double() for p in (z, weights, beta, wv, bv, out, bo, gain, proj))
    b, n, c = z.shape
    h = weights.shape[1]
    unshifted = read(z, weights, wv, out, gain, proj)
    # Any non-unit row sum would invalidate the common-shift argument.
    fixed = unshifted+project(bv, (out, bo), gain, proj)
    errors = []
    for delta in (beta, -beta):
        vals = F.linear(z+delta, wv, bv-F.linear(delta, wv)).view(b, n, h, c//h)
        y = (vals*weights.transpose(1, 2).unsqueeze(-1)).sum(1).flatten(1)
        errors.append((project(y, (out, bo), gain, proj)-fixed).abs().max())
    return torch.stack(errors)


def capture(reader, seq, bank, role, check):
    layer = reader.blocks[-1]
    att = layer.attn
    raw, offset, err = features(reader, seq[1:], bank, check)
    wq, wk, wv = att.in_proj_weight.chunk(3)
    bq, _, bv = att.in_proj_bias.chunk(3)
    out, bo = att.out_proj.weight, att.out_proj.bias
    gain, proj = reader.visual.ln_post.weight, reader.visual.proj
    bias = project(bv, (out, bo), gain, proj)
    data = {"fixed": raw}
    if role == "sketch" or check:
        z = layer.ln_1(seq).transpose(0, 1)
        n, sites, width = z.shape
        h, d = att.num_heads, width//att.num_heads
        query = F.linear(z[:, 0], wq, bq).reshape(n, h, 1, d)
        keys = F.linear(z[:, 1:], wk).reshape(n, sites-1, h, d).transpose(1, 2)
        weights = ((query @ keys.transpose(-1, -2)).squeeze(-2)*d**-.5).softmax(-1)
        if role == "sketch":
            data["current"] = read(z[:, 1:], weights, wv, out, gain, proj)
        if check:
            patches = z[:2, 1:]
            a = F.linear(patches.double(), bank.double()).transpose(1, 2).softmax(-1)
            args = (layer.ln_1.bias, wv, bv, out, bo, gain, proj)
            checks = [verify(patches, x, *args) for x in (a, F.normalize(weights[:2].double(), p=1, dim=-1))]
            err = torch.cat((err, *checks))
    return data, offset, bias, err


def views(y, offset, bias):
    return {"original": F.normalize(y), "folded": F.normalize(y-offset), "mirror": F.normalize(y+offset),
            "quotient": y, "complete": F.normalize(y+bias)}
