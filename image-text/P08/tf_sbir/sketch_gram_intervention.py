"""Matched interventions in channel space at fixed sketch Gram and mean patch token."""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read, relation_code

PATHS = ("native", "flip", "free", "target_plus", "control_plus", "target_minus", "control_minus")


def subtract(x, basis):
    return x-basis @ (basis.transpose(-1, -2) @ x)


def reflect(x, d):
    return x-2*(x @ d) @ d.transpose(-1, -2)


def energy(x):
    return x.norm(dim=(-1, -2))


def intervention(seq, u, order):
    """Batched CLS followed by patches. Use double precision for the constrained directions."""
    x = seq.double()
    patches = x[:, 1:]
    one = torch.ones_like(x[:, :1])
    keep = torch.cat((one, x[:, :1], patches.mean(1, keepdim=True)), dim=1)
    basis = torch.linalg.qr(keep.transpose(1, 2), mode="reduced").Q
    v = u.transpose(0, 1).double()
    target = patches.transpose(1, 2) @ v
    d = F.normalize(subtract(target, basis), dim=1)
    shuffled = patches.transpose(1, 2) @ v[:, order]
    control = F.normalize(subtract(shuffled, torch.cat((basis, d), dim=2)), dim=1)
    space = torch.linalg.qr(torch.cat((one, x), dim=1).transpose(1, 2), mode="reduced").Q
    probe = torch.randn(x.shape[-1], generator=torch.Generator().manual_seed(42), dtype=torch.double)
    probe = probe.to(x.device).view(1, -1, 1).expand(len(x), -1, -1)
    null = F.normalize(subtract(probe, space), dim=1)
    pd, pc = energy(x @ d), energy(x @ control)
    common = torch.minimum(pd, pc)
    def match(direction, amplitude, sign):
        scale = (common/amplitude.clamp_min(1e-14)).clamp_max(1)[:, None, None]
        tilt = direction*scale+sign*null*(1-scale.square()).clamp_min(0).sqrt()
        return reflect(x, tilt)
    variants = [x, reflect(x, d), reflect(x, control)]
    for sign in (1., -1.):
        variants.extend((match(d, pd, sign), match(control, pc, sign)))
    table = torch.stack(variants)
    gram = table @ table.transpose(-1, -2)
    mu = table[:, :, 1:].mean(2)
    distance = energy(table-x)
    response = energy(table[:, :, 1:].transpose(-1, -2) @ v-target)
    diagnostic = torch.stack((distance/energy(x), response/energy(target).clamp_min(1e-14)), dim=-1)
    errors = torch.stack(((energy(gram-gram[0])/energy(gram[0])).max(), (mu-mu[0]).abs().max(),
                          (table[:, :, 0]-x[:, 0]).abs().max(), (table.mean(-1)-x.mean(-1)).abs().max(),
                          (distance[3:]-2*common).abs().max(), response[[2, 4, 6]].max()))
    return table.to(seq.dtype), diagnostic.transpose(0, 1), errors


def extract(reader, pixels, filters, grid, depth=8):
    v = reader.visual
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    seq = v.ln_pre(raw).transpose(0, 1)
    for layer in reader.blocks[:depth]:
        seq = layer(seq)
    table, diagnostic, errors = intervention(seq.transpose(0, 1), u, order)
    batch = table.flatten(0, 1)
    layout = relation_code(batch[:, 1:], grid).reshape(len(PATHS), len(pixels), -1)
    err = (layout-layout[:1]).abs().max()
    x = batch.transpose(0, 1)
    for layer in reader.blocks[depth:-1]:
        x = layer(x)
    visuals = static_patch_read.read(reader, x[1:], filters)
    return visuals.reshape(len(PATHS), len(pixels), -1), diagnostic, torch.cat((errors, err.double().reshape(1)))
