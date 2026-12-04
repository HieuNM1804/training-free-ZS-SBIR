"""Bind measured sketch proportions to one CLIP text direction for direct RGB cosine."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize


def axis_variance(marginal, mass):
    coordinate = np.arange(len(marginal), dtype=np.float64)
    center = marginal @ coordinate / mass
    return marginal @ np.square(coordinate - center) / mass


def ink_anisotropy(path: Path):
    with Image.open(path) as image:
        if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            paper = Image.new('RGBA', rgba.size, 'white')
            image = Image.alpha_composite(paper, rgba)
        ink = 255.0 - np.asarray(image.convert('L'), dtype=np.float64)
    mass = ink.sum()
    if mass == 0:
        return 0.0
    horizontal = axis_variance(ink.sum(axis=0), mass)
    vertical = axis_variance(ink.sum(axis=1), mass)
    spread = horizontal + vertical
    return (horizontal - vertical) / spread if spread > 0 else 0.0


def descriptor_differences(encoder, words, domain):
    names = [*words, 'object']
    phrases = [
        f'a {domain} of the {name} with a {shape} silhouette.'
        for name in names for shape in ('wide', 'tall')
    ]
    vectors = encoder.encode(phrases).cuda().double().reshape(len(names), 2, -1)
    assert encoder.truncated == 0
    half_chords = (vectors[:, 0] - vectors[:, 1]) / 2
    return half_chords[:-1], half_chords[-1]


def effective_atoms(base):
    return ((base.target @ base.output_basis) * base.output_scale) @ base.output_basis.T


def complement(vector, basis):
    return vector - ((vector[:, None, :] @ basis) @ basis.mT).squeeze(1)


def binding_queries(atoms, ids, weights, anisotropy, descriptor, generic):
    """This function sees one row per sketch and frozen text. It never takes a photo or label."""
    chosen = atoms[ids]
    baseline = normalize((weights[:, :, None] * chosen).sum(1), dim=-1)
    # SVD of only eight columns also handles linearly dependent selected nouns.
    basis, singular, _ = torch.linalg.svd(chosen.mT.contiguous(), full_matrices=False)
    cutoff = chosen.size(-1) * torch.finfo(chosen.dtype).eps * singular[:, :1]
    basis = basis * (singular > cutoff)[:, None]
    particular = descriptor[ids[:, 0]]
    interaction = particular - generic
    bound = complement(interaction, basis)
    generic_outside = complement(generic.expand_as(bound), basis)
    generic_length = generic_outside.norm(dim=-1, keepdim=True)
    bound_length = bound.norm(dim=-1, keepdim=True)
    assert torch.all((generic_length > 1e-12) | (bound_length < 1e-12))
    matched_generic = normalize(generic_outside, dim=-1) * bound_length
    cue = anisotropy[:, None]
    deltas = {
        'bound': cue * bound,
        'reversed': -cue * bound,
        'generic': cue * matched_generic,
        'without_projection': cue * interaction,
        'without_subtraction': cue * complement(particular, basis),
        'raw_modifier': cue * particular,
    }
    vectors = {name: normalize(baseline + delta, dim=-1) for name, delta in deltas.items()}
    angles = {name: (v - baseline).norm(dim=-1) for name, v in vectors.items()}
    checks = {
        'noun_span_leakage': float((deltas['bound'][:, None] @ normalize(chosen, dim=-1).mT).abs().max()),
        'reversed_angle_error': float((angles['reversed'] - angles['bound']).abs().max()),
        'generic_angle_error': float((angles['generic'] - angles['bound']).abs().max()),
    }
    assert max(checks.values()) < 3e-10, checks
    vectors['baseline'] = baseline
    assert all(v.isfinite().all() for v in vectors.values())
    return vectors, deltas['bound'], angles['bound'], checks
