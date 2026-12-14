"""Separate scalar layout, low-rank structure, and downstream patch relations in a single image."""

import torch
from torch.nn import functional as F

from tf_sbir.patch_input_domain import center, split_filters
from tf_sbir.patch_relation_geometry import remove


def edge_code(gram, grid):
    # Euclidean distances modulo additive site effects and common displacements.
    return remove(remove(-2*gram[:, grid.left, grid.right], grid.site), grid.partial)


def unit(z):
    return F.normalize(z, dim=1).float()


def scalar_code(field, grid):
    # A scalar field has no within-token coordinate mean to remove.
    f = field.double() - field.double().mean(1, keepdim=True)
    return unit(edge_code(f[:, :, None]*f[:, None, :], grid))


def gram(points):
    x = center(points.double())
    x = x-x.mean(1, keepdim=True)
    return x @ x.transpose(1, 2)


def spectrum(g, grid):
    # Leading eigenvector sign cancels in the outer product.
    val, vec = torch.linalg.eigh(g.cpu())
    eig = val[:, -1:].to(g.device)
    axis = vec[:, :, -1:].to(g.device)
    part = eig[:, None] * axis @ axis.transpose(1, 2)
    all_edges = edge_code(g, grid)
    leading = edge_code(part, grid)
    tail = edge_code(g-part, grid)
    error = (all_edges-leading-tail).abs().amax(1)/all_edges.abs().amax(1).clamp_min(1e-15)
    share = eig[:, 0] / g.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-15)
    return unit(leading), unit(tail), share, error


def trace(reader, pixels, grid):
    v = reader.visual
    dc, detail, position, full = split_filters(v, pixels)
    y = center((full+position).double())
    energy = y.square().sum(-1)
    share = (center(dc.double())*y).sum(-1)/energy.clamp_min(1e-15)
    values = {"share": scalar_code(share, grid), "energy": scalar_code(energy, grid),
              "detail": unit(edge_code(gram(detail), grid)), "constant": unit(edge_code(gram(dc), grid)),
              "content": unit(edge_code(gram(full), grid)), "raw": unit(edge_code(gram(y), grid))}
    cls = v.class_embedding.expand(len(pixels), 1, -1)
    seq = v.ln_pre(torch.cat([cls, full], 1) + v.positional_embedding).transpose(0, 1)
    values["layer00"] = unit(edge_code(gram(seq[1:].transpose(0, 1)), grid))
    for j, block in enumerate(reader.blocks, 1):
        seq = block(seq)
        points = seq[1:].transpose(0, 1)
        g = gram(points)
        values[f"layer{j:02}"] = unit(edge_code(g, grid))
        if j == 8:
            values["pc1"], values["tail"], fraction, error = spectrum(g, grid)
            centered = center(points.double())
            centered = centered - centered.mean(1, keepdim=True)
            values["radius"] = scalar_code(centered.norm(dim=2), grid)
            angular = F.normalize(centered, dim=2)
            values["angular"] = unit(edge_code(angular @ angular.transpose(1, 2), grid))
    return values, fraction, error


def partial(features, reference):
    """Split a unit relation into a parallel component and orthogonal remainder."""
    t, u = features.double(), F.normalize(reference.double(), dim=1)
    projection = (t*u).sum(1, keepdim=True)*u
    return projection.float(), (t-projection).float()
