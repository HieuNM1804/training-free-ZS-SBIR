"""Cosine to a coarse noun after quotienting variability among its public modifiers."""
import hashlib
import re

import numpy as np
import torch


def literal_families(words, coarse_count):
    tokens = [tuple(re.findall(r"[a-z0-9]+", w.lower())) for w in words]
    lookup = {t: i for i, t in enumerate(tokens[:coarse_count])}
    if len(lookup) != coarse_count:
        raise ValueError("Coarse words have ambiguous tokenizations")
    groups = [[] for _ in range(coarse_count)]
    for j in range(coarse_count, len(words)):
        term = tokens[j]
        head = next((lookup[term[i:]] for i in range(1, len(term)) if term[i:] in lookup), None)
        if head is not None:
            groups[head].append(j)
    return groups


def tangent_basis(samples, head):
    x = samples - np.outer(samples @ head, head)
    _, s, vectors = np.linalg.svd(x, full_matrices=False)
    rank = int((s > s[0] * max(x.shape) * np.finfo(x.dtype).eps).sum()) if len(s) else 0
    return vectors[:rank]


def build_geometry(atoms, words, coarse_count):
    groups = literal_families(words, coarse_count)
    heads = atoms[:coarse_count] / np.linalg.norm(atoms[:coarse_count], axis=1, keepdims=True)
    centered = {}
    pool = []
    owners = []
    for i, family in enumerate(groups):
        if len(family) >= 2:
            children = atoms[family]
            centered[i] = children - children.mean(axis=0)
            pool.append(centered[i])
            owners.extend([i]*len(family))
    directions = np.concatenate(pool)
    owners = np.asarray(owners)
    rng = np.random.default_rng(8407)
    permutation = rng.permutation(atoms.shape[1])
    signs = rng.choice([-1., 1.], size=atoms.shape[1])
    packed = {n: [] for n in ("modifier", "foreign", "rotated")}
    coarse_index = []
    ranks = np.zeros(coarse_count, dtype=np.int64)
    for i, differences in centered.items():
        head = heads[i]
        basis = tangent_basis(atoms[groups[i][1:]] - atoms[groups[i][0]], head)
        rank = len(basis)
        if not rank:
            continue
        assert rank < len(groups[i])
        ranks[i] = rank
        hashed = int.from_bytes(hashlib.sha256(words[i].encode()).digest()[:8], "little")
        foreign_order = np.random.default_rng(hashed).permutation(np.flatnonzero(owners != i))
        count = rank
        foreign = tangent_basis(directions[foreign_order[:count]], head)
        while len(foreign) < rank:
            count += 1
            if count > len(foreign_order):
                raise ValueError("Foreign text differences do not span the required rank")
            foreign = tangent_basis(directions[foreign_order[:count]], head)
        rotated = basis[:, permutation] * signs
        axis = head[permutation]*signs - head
        if np.linalg.norm(axis) > 1e-14:
            axis = axis / np.linalg.norm(axis)
            rotated = rotated - 2*np.outer(rotated @ axis, axis)
        for name, vectors in (("modifier", basis), ("foreign", foreign[:rank]), ("rotated", rotated)):
            assert np.max(abs(vectors @ head)) < 1e-9
            assert np.max(abs(vectors @ vectors.T - np.eye(rank))) < 1e-9
            packed[name].append(vectors)
        coarse_index.extend([i]*rank)
    result = {k:torch.from_numpy(np.concatenate(v)) for k,v in packed.items()}
    result.update(heads=torch.from_numpy(heads), rank=torch.from_numpy(ranks),
                  owner=torch.tensor(coarse_index, dtype=torch.int64))
    return result, groups


def score_nouns(u, coarse, bank):
    raw = u @ coarse.T
    unit_cos = u @ bank["heads"].T
    rank_fraction = bank["rank"].to(u.dtype) / (u.shape[1] - 1)
    null_remaining = 1 - (1-unit_cos.square())*rank_fraction
    owner = bank["owner"].expand(len(u), -1)
    results = {"baseline":raw}
    for n in ("modifier","foreign","rotated"):
        components = u @ bank[n].T
        energy = torch.zeros_like(raw).scatter_add_(1, owner, components.square())
        remaining = 1-energy
        assert remaining.min() > 1e-12
        results[n] = raw * (null_remaining / remaining).sqrt()
        if n == "modifier":
            results["uncorrected"] = raw / remaining.sqrt()
    return results
