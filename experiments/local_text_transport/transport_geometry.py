"""Analytic orthogonal transport from frozen paired public text anchors (unique module name)."""
import torch


@torch.inference_mode()
def local_transport(x, source, target, weights):
    """Weighted Procrustes, with identity-nearest null-space completion.

    Work in span(source,target), leaving its orthogonal complement unchanged.
    This avoids arbitrary rotations of directions unconstrained by eight pairs.
    All arrays are float64; each batch row is an independent query.
    """
    k = source.shape[1]
    basis, _ = torch.linalg.qr(torch.cat([source, target], 1).transpose(1, 2), mode='reduced')
    a = source @ basis
    b = target @ basis
    covariance = a.transpose(1, 2) @ (weights[:, :, None] * b)
    u, singular, vh = torch.linalg.svd(covariance, full_matrices=True)
    tolerance = covariance.shape[-1] * torch.finfo(covariance.dtype).eps * singular[:, :1]
    assert bool((singular[:, k-1:k] > tolerance).all())
    assert bool((singular[:, k:] < 100 * tolerance).all())
    v = vh.transpose(1, 2)
    ur, vr = u[:, :, :k], v[:, :, :k]
    un, vn = u[:, :, k:], v[:, :, k:]
    nu, _, nvh = torch.linalg.svd(un.transpose(1, 2) @ vn)
    rotation = ur @ vr.transpose(1, 2) + un @ (nu @ nvh) @ vn.transpose(1, 2)
    coordinates = (x[:, None, :] @ basis)
    projected = (coordinates @ basis.transpose(1, 2)).squeeze(1)
    mapped_projection = (coordinates @ rotation @ basis.transpose(1, 2)).squeeze(1)
    mapped = x - projected + mapped_projection
    identity = torch.eye(rotation.shape[-1], dtype=x.dtype, device=x.device)
    diagnostics = {
        'orthogonality_error': (rotation.transpose(1, 2) @ rotation - identity).abs().amax((1, 2)),
        'norm_error': (mapped.norm(dim=-1) - x.norm(dim=-1)).abs(),
        'anchor_error_before': ((a-b).square().sum(-1)*weights).sum(-1),
        'anchor_error_after': ((a@rotation-b).square().sum(-1)*weights).sum(-1),
        'unconstrained_energy': (x-projected).square().sum(-1),
        'rotation_distance': (rotation-identity).square().sum((1, 2)).sqrt(),
    }
    assert float(diagnostics['orthogonality_error'].max()) < 1e-10
    assert float(diagnostics['norm_error'].max()) < 1e-10
    assert bool((diagnostics['anchor_error_after'] <= diagnostics['anchor_error_before'] + 1e-10).all())
    return mapped, mapped_projection, diagnostics


@torch.inference_mode()
def one_anchor_transport(x, source, target):
    """Unique minimal proper rotation in the plane of one anchor pair."""
    cosine = (source*target).sum(-1).clamp(-1, 1)
    sine = (1-cosine.square()).clamp_min(1e-30).sqrt()
    tangent = (target-cosine[:, None]*source)/sine[:, None]
    a = (x*source).sum(-1)
    b = (x*tangent).sum(-1)
    return x + ((cosine-1)*a-sine*b)[:, None]*source + (sine*a+(cosine-1)*b)[:, None]*tangent
