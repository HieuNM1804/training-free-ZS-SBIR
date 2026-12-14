"""A direct residual projection preserving the relative size of the sketch contrast."""

import torch

from tf_sbir.sketch_contrast_transport import axis, project, relation_code, static_patch_read

PATHS = ("native", "fraction", "permuted", "opposite", "direction")


def center(x):
    x = x-x.mean(2, keepdim=True)
    return x-x.mean(0, keepdim=True)


def magnitude(x):
    return x.norm(dim=(0, 2), keepdim=True)


def decompose(x, u):
    y = center(x)
    along = project(y, u)
    rest = y-along
    return along, rest, magnitude(along), magnitude(rest)


def unit(x, length):
    return x/length.clamp_min(1e-20)


def transform(x, z, u, key):
    """Project the centered patch table of x+attention onto an angular constraint.

    The shared output and the per-site channel means cancel out of the distance
    minimization. For a zero projected component, orient it along the input.
    """
    old, other, a, b = decompose(x, u)
    current, residual, d, t = decompose(z, u)
    c = unit(a, (a.square()+b.square()).sqrt())
    s = unit(b, (a.square()+b.square()).sqrt())
    after = unit(d, (d.square()+t.square()).sqrt())
    # A nominally zero component can carry tiny non-centered roundoff.
    # Do not amplify that error into the replacement direction.
    eps = torch.finfo(z.dtype).eps**.5
    direction = torch.where(d > eps*t, unit(current, d), unit(old, a))
    normal = torch.where(t > eps*d, unit(residual, t), unit(other, b))
    if key == "direction":
        # Keep both output lengths but revert the channel direction of the contrast.
        change = d*torch.where(a > eps*b, unit(old, a), direction)-current
    else:
        length = c*d+s*t
        proposed = length*(c*direction+s*normal)
        # Enforce a lower bound, or an upper bound as a falsifying control.
        violation = (d*s > t*c) if key == "opposite" else (d*s < t*c)
        change = torch.where(violation, proposed-current-residual, 0.)
    stats = torch.stack((c.square(), after.square(), unit(magnitude(change), magnitude(center(z)))), dim=-1)
    return z+change, stats[0, :, 0]


def trace(reader, pixels, filters, grid, keys=PATHS, depth=8):
    visual = reader.visual
    raw = visual.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((visual.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+visual.positional_embedding
    u = axis(raw[:, 1:], visual.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    start = visual.ln_pre(raw).transpose(0, 1)
    states = (start,)*len(keys)
    records, checks = [], []
    for layer in reader.blocks[:depth]:
        joined = torch.cat(states, dim=1)
        z = joined+layer.attention(layer.ln_1(joined))
        mlp = layer.mlp(layer.ln_2(z))
        direct, meta = [], []
        for name, x, v in zip(keys, states, z.chunk(len(keys), dim=1), strict=True):
            adj, stat = transform(x[1:], v[1:], u[order] if name == "permuted" else u, name)
            direct.append(v if name == "native" else torch.cat((v[:1], adj)))
            if name == "native":
                stat[:, 2] = 0
            if name == "fraction":
                _, _, a, b = decompose(adj, u)
                actual = a.square()/(a.square()+b.square()).clamp_min(1e-20)
                checks.append((actual.flatten()-stat[:, :2].max(1).values).abs().max())
            meta.append(stat)
        out = torch.cat(direct, dim=1)+mlp
        states = out.chunk(len(keys), dim=1)
        records.append(torch.stack(meta, dim=1))
    layout = relation_code(out[1:].transpose(0, 1), grid)
    for layer in reader.blocks[depth:-1]:
        out = layer(out)
    values = static_patch_read.read(reader, out[1:], filters)
    output = {k: (v, r) for k, v, r in zip(keys, values.chunk(len(keys)), layout.chunk(len(keys)), strict=True)}
    return output, torch.stack(records, dim=2), torch.stack(checks).max()
