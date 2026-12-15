"""A joint rotation of all 49 writes while preserving their two endpoints."""

import torch
from torch.nn import functional as F


def frames(axes, normal):
    """Orthonormal row triples in the orthogonal complement of two fixed rows."""
    out = normal-(normal@axes.T)@axes
    basis = []
    for j in range(3):
        v = out[:,j]
        for row in basis:
            v = v-(v*row).sum(1,keepdim=True)*row
        basis.append(F.normalize(v,dim=1))
    return torch.stack(basis,1)


def root_and_basis(matrix):
    value,u = torch.linalg.eigh(matrix@matrix.T)
    if not (value>0).all():
        raise ValueError("Expected three independent spatial coordinates")
    root = (u*value.sqrt()[None])@u.T
    # Reuse the positive spectral factors. No additional dense solver is needed.
    base = ((u/value.sqrt()[None])@u.T)@matrix
    return root,base


def rotate(writes, axes, before, target, seed_vector):
    """Map ordered rows using three reflections, then repair the determinant."""
    rows = torch.cat((before,writes))
    for i in range(3):
        v = rows[i]-target[i]
        if v.norm()<1e-10:
            raise ValueError("Degenerate frame in the diagnostic rotation")
        u = F.normalize(v,dim=0)
        rows = rows-2*(rows@u)[:,None]*u
    block = torch.cat((axes,target))
    u = F.normalize(seed_vector-(seed_vector@block.T)@block,dim=0)
    rows = rows-2*(rows@u)[:,None]*u
    return rows[3:],rows[:3]
