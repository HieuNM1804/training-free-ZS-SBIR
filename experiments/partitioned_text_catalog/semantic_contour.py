"""Contrast-invariant contour relations on the original CLIP patch grid."""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize, pad


def luminance(pixels):
    p = pixels.double()
    mean = p.new_tensor((.48145466, .4578275, .40821073))[None, :, None, None]
    std = p.new_tensor((.26862954, .26130258, .27577711))[None, :, None, None]
    rgb = (p * std + mean).clamp(0, 1)
    return (rgb * p.new_tensor((.299, .587, .114))[None, :, None, None]).sum(1)


def patch_edges(gray):
    assert gray.shape[-2:] == (224, 224)
    image = pad(gray[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
    dx = image[:, 1:-1, 2:] - image[:, 1:-1, :-2]
    dy = image[:, 2:, 1:-1] - image[:, :-2, 1:-1]
    energy = dx.square() + dy.square()
    sources = torch.stack((energy, dx.square() - dy.square(), 2 * dx * dy), dim=-1)
    sums = sources.reshape(-1, 7, 32, 7, 32, 3).sum((2, 4)).reshape(-1, 49, 3)
    mass = sums[..., 0]
    axial = sums[..., 1:] / torch.where(mass > 0, mass, 1.).unsqueeze(-1)
    return mass, axial


@dataclass
class Layout:
    left: torch.Tensor
    right: torch.Tensor
    bins: torch.Tensor
    distances: int
    chord_cos: torch.Tensor
    chord_sin: torch.Tensor

    @classmethod
    def grid(cls, device):
        indices = torch.arange(49, device=device)
        x, y = indices % 7, indices // 7
        i, j = torch.triu_indices(49, 49, offset=1, device=device)
        dx, dy = (x[j] - x[i]).double(), (y[j] - y[i]).double()
        radius = dx.square() + dy.square()
        values, bins = radius.unique(return_inverse=True)
        return cls(i, j, bins, len(values), (dx.square() - dy.square()) / radius, 2 * dx * dy / radius)

    def relations(self, axial):
        a, b = axial[:, self.left], axial[:, self.right]
        same = (a * b).sum(-1)
        chord = ((a[..., 0] + b[..., 0]) * self.chord_cos + (a[..., 1] + b[..., 1]) * self.chord_sin) / 2
        real = a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1]
        imag = a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]
        mirrored = real * (self.chord_cos.square() - self.chord_sin.square())
        mirrored = mirrored + imag * (2 * self.chord_cos * self.chord_sin)
        return torch.stack((same, chord, mirrored), dim=-1).clamp(-1, 1)

    def descriptor(self, mass, relation):
        return self.pair_descriptor(mass[:, self.left] * mass[:, self.right], relation)

    def pair_descriptor(self, joint, relation):
        stats = torch.cat((joint[..., None], joint[..., None] * relation), dim=-1)
        hist = stats.new_zeros((len(stats), self.distances, 4))
        hist.index_add_(1, self.bins, stats)
        radial, signed = hist[..., :1], hist[..., 1:]
        outcomes = torch.stack((radial + signed, radial - signed), dim=-1).clamp_min(0)
        return (normalize(outcomes.flatten(1).sqrt(), dim=-1, eps=1e-100),
                normalize(radial.squeeze(-1).sqrt(), dim=-1, eps=1e-100))


def agreement(a, b):
    # A constant image has no usable contour pairs.
    valid = (a.square().sum(-1) > 0) & (b.square().sum(-1) > 0)
    coefficient = (a * b).sum(-1).clamp(0, 1)
    return torch.where(valid, coefficient, 1.)


def relative_to_unguided(guided, unguided):
    total = guided + unguided
    return (guided - unguided) / torch.where(total > 0, total, 1.)


def verify(gray, layout):
    base_mass, base_axial = patch_edges(gray)
    new_mass, new_axial = patch_edges(.8 - .6 * gray)
    d, radius = layout.descriptor(base_mass, layout.relations(base_axial))
    move, _ = layout.descriptor(new_mass, layout.relations(new_axial))
    angular_mass = d.reshape(len(d), layout.distances, 3, 2).square().sum((-2, -1))
    rotated_mass, rotated_axial = patch_edges(gray.rot90(1, dims=(-2, -1)))
    rotated, _ = layout.descriptor(rotated_mass, layout.relations(rotated_axial))
    checks = dict(energy_scale=float((new_mass - .36 * base_mass).abs().max()),
                  affine_descriptor=float((d - move).abs().max()),
                  spatial_rotation=float((d - rotated).abs().max()),
                  distance_marginal=float((angular_mass - radius.square()).abs().max()),
                  neutral_factor=float(relative_to_unguided(radius, radius).abs().max()))
    assert max(checks.values()) < 1e-7, checks
    return checks
