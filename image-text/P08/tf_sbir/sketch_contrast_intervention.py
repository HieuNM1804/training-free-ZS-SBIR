"""Remove, reflect, or uniformly shrink the spatial variation of a direct attention write."""

import torch

from tf_sbir.sketch_contrast_transport import axis, project, relation_code, static_patch_read


def energy(x):
    return x.double().square().sum((0, 2))


def interventions(a, u, order):
    """Patch-only sequence, batch dimension second. Keep the spatial mean."""
    mean = a.mean(0, keepdim=True)
    centered = a-mean
    delta, null = project(centered, u), project(centered, u[order])
    base = energy(centered)
    ratio = (energy(delta)/base.clamp_min(1e-30)).clamp(0, 1)
    factor = (1-ratio).sqrt().to(a.dtype)[None, :, None]
    writes = {"drop": a-delta, "reflect": a-2*delta, "shrink": mean+factor*centered, "permuted": a-null}
    denom = base.clamp_min(1e-30)
    err = torch.stack(((energy(writes["reflect"]-mean)-base).abs()/denom,
                       (energy(writes["shrink"]-mean)-energy(writes["drop"]-mean)).abs()/denom))
    return writes, torch.stack((ratio, energy(null)/denom), dim=1), err.max()


def trace(reader, pixels, filters, grid, depth=8):
    visual = reader.visual
    raw = visual.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((visual.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+visual.positional_embedding
    u = axis(raw[:, 1:], visual.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    native = visual.ln_pre(raw).transpose(0, 1)
    out, fractions, errors = {}, [], []
    for i, layer in enumerate(reader.blocks[:depth]):
        a = layer.attention(layer.ln_1(native))
        z = native+a
        native = z+layer.mlp(layer.ln_2(z))
        writes, ratio, err = interventions(a[1:], u, order)
        errors.append(err)
        fractions.append(ratio)
        # Replace the direct branch only. Keep the current MLP output
        # exactly as computed, then propagate the changed state normally.
        cat = torch.cat([torch.cat((native[:1], native[1:]+(v-a[1:]))) for v in writes.values()], dim=1)
        for later in reader.blocks[i+1:depth]:
            cat = later(cat)
        layout = relation_code(cat[1:].transpose(0, 1), grid)
        for later in reader.blocks[depth:-1]:
            cat = later(cat)
        visual = static_patch_read.read(reader, cat[1:], filters)
        for key, v, r in zip(writes, visual.chunk(len(writes)), layout.chunk(len(writes)), strict=True):
            out[key+str(i+1)] = v, r
    return out, torch.stack(fractions, dim=1), torch.stack(errors).max()
