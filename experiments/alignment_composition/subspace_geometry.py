"""Geometry controls, named separately from the baseline geometry module."""
import torch
from torch.nn.functional import normalize


def log_map(x, mu):
    dot = (x @ mu).clamp(-1., 1.)
    angle = dot.acos()
    sine = (1 - dot.square()).clamp_min(0).sqrt()
    scale = torch.where(angle < 1e-7, torch.ones_like(angle), angle / sine.clamp_min(1e-15))
    assert float(dot.min()) > -1 + 1e-10, 'Antipode outside valid log chart'
    return (x - dot[:, None] * mu) * scale[:, None]


def basis(text, rank=50, tangent=False):
    mu = normalize(text.mean(0), dim=0)
    x = log_map(text, mu) if tangent else text
    _, singular, vh = torch.linalg.svd(x, full_matrices=False)
    columns = vh[:rank].T
    assert float(singular[rank - 1]) > 1e-8
    error = float((columns.T @ columns - torch.eye(rank, device=text.device, dtype=text.dtype)).abs().max())
    assert error < 1e-12
    return columns, mu, singular


def rotation(source, target):
    source, target = normalize(source, dim=0), normalize(target, dim=0)
    middle = normalize(source + target, dim=0)
    eye = torch.eye(len(source), device=source.device, dtype=source.dtype)
    def reflection(a, b):
        difference = a - b
        norm2 = difference.square().sum()
        return eye if float(norm2) < 1e-24 else eye - 2 * difference[:, None] * difference[None] / norm2
    # Row-vector convention. H1 acts first, followed by H2.
    result = reflection(source, middle) @ reflection(middle, target)
    errors = dict(mean_mapping=float((source @ result - target).abs().max()),
                  orthogonality=float((result.T @ result - eye).abs().max()))
    assert max(errors.values()) < 1e-10, errors
    return result, errors


def projected(x, columns, mu):
    direct = normalize(x @ columns, dim=-1)
    explicit = normalize(log_map(x, mu) @ columns, dim=-1)
    error = float((direct - explicit).abs().max())
    assert error < 1e-10, error
    return direct, error
