"""Prevent direct attention writes from changing one input-defined spatial contrast."""

import torch
from torch.nn import functional as F

from tf_sbir import static_patch_read
from tf_sbir.patch_relation_retrieval import relation_code

PATHS = ("native", "protect", "permuted", "through", "both", "keep", "shared")


def axis(raw, eps):
    """Initial inverse standard deviation, centered and normalized over patches only."""
    r = torch.rsqrt(raw.double().var(dim=-1, correction=0)+eps)
    return F.normalize(r-r.mean(1, keepdim=True), dim=1).T.unsqueeze(-1).to(raw.dtype)


def project(write, u):
    return u*(u*write).sum(0, keepdim=True)


def paths(x, u, order):
    """Pair of writes to direct and pre-MLP inputs. CLS is untouched everywhere."""
    a = x[1:]
    delta = project(a, u)
    shuffled = project(a, u[order])
    mean = a.mean(0, keepdim=True).expand_as(a)
    base = a-delta
    choices = {"native": (a, a), "protect": (base, a), "permuted": (a-shuffled, a),
               "through": (a, base), "both": (base, base), "keep": (mean+delta, a),
               "shared": (mean, a)}
    return {k: (torch.cat((x[:1], d)), torch.cat((x[:1], v))) for k, (d, v) in choices.items()}


def trace(reader, pixels, filters, grid, keys=PATHS, depth=8):
    """One treatment per trajectory. Only sketch visual readouts are replaced."""
    visual = reader.visual
    patches = visual.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((visual.class_embedding.expand(len(pixels), 1, -1), patches), dim=1)
    raw = raw+visual.positional_embedding
    u = axis(raw[:, 1:], visual.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    start = visual.ln_pre(raw).transpose(0, 1)
    states = (start,)*len(keys)
    for layer in reader.blocks[:depth]:
        joined = torch.cat(states, dim=1)
        writes = layer.attention(layer.ln_1(joined)).chunk(len(keys), dim=1)
        effects = [paths(a, u, order)[k] for k, a in zip(keys, writes, strict=True)]
        direct, before = zip(*effects, strict=True)
        out = joined+torch.cat(direct, dim=1)+layer.mlp(layer.ln_2(joined+torch.cat(before, dim=1)))
        states = out.chunk(len(keys), dim=1)
    layout = relation_code(out[1:].transpose(0, 1), grid)
    for layer in reader.blocks[depth:-1]:
        out = layer(out)
    values = static_patch_read.read(reader, out[1:], filters)
    return {k: (v, r) for k, v, r in zip(keys, values.chunk(len(keys)), layout.chunk(len(keys)), strict=True)}
