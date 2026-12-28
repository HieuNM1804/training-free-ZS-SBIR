"""Translation of the final LayerNorm offset is invisible to CLIP's Q, K and V.

All probes are functional identities on frozen tensors. Never edit the checkpoint.
The old patch read omits the value bias before its first normalization.
"""

import torch
from torch.nn import functional as F

KEYS = ("original", "folded", "mirror", "quotient", "quotient_folded", "quotient_mirror")


def read(z, weights, value, output, gain, proj):
    """Unnormalized projected message from patch-conditional attention weights."""
    n, sites, width = z.shape
    heads = weights.shape[-2]
    v = F.linear(z, value).view(n, sites, heads, width//heads).transpose(1, 2)
    raw = F.linear((weights.unsqueeze(-2) @ v).squeeze(-2).flatten(-2), output)
    return ((raw-raw.mean(-1, keepdim=True))*gain) @ proj


def translation(beta, value, output, gain, proj):
    vec = F.linear(F.linear(beta, value), output)
    return ((vec-vec.mean(-1, keepdim=True))*gain) @ proj


def probe(z, beta, bank, qkv, bias, output, gain, proj):
    """Check QKV preservation and the predicted change in the unnormalized descriptor."""
    z, beta, bank, qkv, bias, output, gain, proj = (
        t.double() for t in (z, beta, bank, qkv, bias, output, gain, proj))
    wv = qkv.chunk(3)[2]
    ref = F.linear(z, qkv, bias)
    weights = F.linear(z, bank).transpose(1, 2).softmax(-1)
    origin = read(z, weights, wv, output, gain, proj)
    vector = translation(beta, wv, output, gain, proj)
    errors = []
    for delta in (-beta, beta):
        moved = F.linear(z+delta, qkv, bias-F.linear(delta, qkv))
        alpha = F.linear(z+delta, bank).transpose(1, 2).softmax(-1)
        raw = read(z+delta, alpha, wv, output, gain, proj)
        offset = translation(delta, wv, output, gain, proj)
        errors.extend(((moved-ref).abs().max(), (alpha-weights).abs().max(),
                       (raw-origin-offset).abs().max()))
    return torch.stack(errors).view(2, 3).amax(0), vector


def features(reader, patches, bank, check=False):
    block = reader.blocks[-1]
    att = block.attn
    z = block.ln_1(patches).transpose(0, 1)
    args = (att.out_proj.weight, reader.visual.ln_post.weight, reader.visual.proj)
    qkv, beta = att.in_proj_weight, block.ln_1.bias
    wv = qkv.chunk(3)[2]
    weights = F.linear(z, bank).transpose(1, 2).softmax(-1)
    raw = read(z, weights, wv, *args)
    offset = translation(beta, wv, *args)
    error = None
    if check:
        from tf_sbir.static_patch_read import pool
        e, v = probe(z[:2], beta, bank, qkv, att.in_proj_bias, *args)
        baseline = pool(reader, z, weights)
        error = torch.cat((e, (v-offset).abs().max()[None], (F.normalize(raw)-baseline).abs().max()[None]))
    return raw, offset, error


def views(raw, offset):
    fixed = (raw, raw-offset, raw+offset)
    return dict(zip(KEYS, (*(F.normalize(x) for x in fixed), *fixed), strict=True))
