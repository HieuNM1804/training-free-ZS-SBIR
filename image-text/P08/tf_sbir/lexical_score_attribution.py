"""Exact four-factor accounting for an overlap of independent probability vectors."""

from math import comb
import torch


AXES = ("sketch_norm","sketch_direction","photo_norm","photo_direction")


def mix(initial,final):
    """Indices use bit zero for the radius and bit one for the unit vector."""
    a = initial.norm(dim=1,keepdim=True)
    b = final.norm(dim=1,keepdim=True)
    return (initial,initial*(b/a),final*(a/b),final)


def decompose(table):
    """Average the 24 paths from mask 0 to 15, preserving interaction terms."""
    if table.shape[1]!=16:
        raise ValueError("Expected all 16 coalitions")
    effects=[]
    for j in range(4):
        bit = 1<<j
        pieces = [(table[:,s+bit]-table[:,s])/(4*comb(3,s.bit_count())) for s in range(16) if not s&bit]
        effects.append(sum(pieces))
    return torch.stack(effects,1)
