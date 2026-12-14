"""Can a spatially uniform message change centered patch geometry through the MLP?"""

import torch

from tf_sbir.patch_relation_retrieval import relation_code


def centered(x):
    return x-x.mean(-1, keepdim=True)


def inverse(x, eps):
    return torch.rsqrt(x.square().mean(-1, keepdim=True)+eps)


def inputs(norm, x, m, fixed):
    """Only patch tokens. Original and foreign means have no dependence on patch index."""
    u, v = centered(x), centered(m)
    s, t = inverse(u, norm.eps), inverse(u+v, norm.eps)
    w, b = norm.weight, norm.bias
    base = norm(x)
    # Keep the direct residual unchanged. Swap the numerator and denominator
    # of the normalized input separately before the affine part of LayerNorm.
    return {"parallel": base, "mean": norm(x+m), "fixed": norm(x+fixed),
            "numerator": w*((u+v)*s)+b, "denominator": w*(u*t)+b,
            "uniform": base+w*v*s.mean(0, keepdim=True)}


def collect(reader, seq, depth=8):
    """Compute the spatial mean per image at each unmodified block, excluding CLS sites."""
    out = []
    for layer in reader.blocks[:depth]:
        a = layer.attention(layer.ln_1(seq))
        out.append(a[1:].mean(0))
        z = seq+a
        seq = z+layer.mlp(layer.ln_2(z))
    return torch.stack(out)


def trace(reader, seq, grid, fixed, depth=8, replay=False):
    """Use the same native prefix and direct attention branch for every intervention."""
    out, error = {}, seq.new_zeros(3)
    for i, layer in enumerate(reader.blocks[:depth], 1):
        a = layer.attention(layer.ln_1(seq))
        x, m = seq[1:], a[1:].mean(0, keepdim=True)
        z = seq+a
        norm = layer.ln_2
        variants = inputs(norm, x, m, fixed[i-1])
        writes = layer.mlp(torch.cat(list(variants.values()), dim=1)).chunk(len(variants), dim=1)
        rows = torch.cat([(z[1:]+v).transpose(0, 1) for v in writes])
        codes = relation_code(rows, grid).chunk(len(variants))
        out.update({f"{k}{i}": v for k, v in zip(variants, codes, strict=True)})
        if replay:
            sample = (z[1:]+writes[0]).transpose(0, 1)
            # A shared vector vanishes if added AFTER the MLP. A uniform
            # pre-activation change can only vary by site through QuickGELU.
            shifted = relation_code(sample+m.transpose(0, 1), grid)
            shared = (writes[1]-writes[0]).mean(0, keepdim=True)
            post = relation_code(sample+shared.transpose(0, 1), grid)
            u = centered(x)+centered(m)
            restored = norm.weight*(u*inverse(u, norm.eps))+norm.bias
            error = torch.maximum(error, torch.stack(((codes[0]-shifted).abs().max(),
                                (codes[0]-post).abs().max(), (restored-variants["mean"]).abs().max())))
        seq = z+layer.mlp(norm(z))
    return out, error
