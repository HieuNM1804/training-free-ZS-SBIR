"""Test for a coherent C4 correspondence between two independently observed orbits."""
from itertools import permutations
from math import log

import torch


def layout(device):
    orders = list(permutations(range(4)))
    rotations = [tuple((i+k)%4 for i in range(4)) for k in range(4)]
    # Reorder the four views of the photo only. The two hypotheses still contain four bijections each.
    scramble = (0,2,1,3)
    scrambled = [tuple(scramble[j] for j in order) for order in rotations]
    weights = torch.zeros(16,24,device=device)
    for p, order in enumerate(orders):
        for i,j in enumerate(order):
            weights[4*i+j,p] = .25
    return weights,[orders.index(o) for o in rotations],[orders.index(o) for o in scrambled]


def compare(q, g, scale, table):
    """Return log likelihood ratios under cyclic correspondence versus a uniform permutation prior."""
    weights, cyclic, scrambled = table
    qn, gn = q.shape[0], g.shape[0]
    sims = (q.reshape(-1,512) @ g.reshape(-1,512).T).reshape(qn,4,gn,4).permute(0,2,1,3)
    mean_pair = sims.mean((-1,-2))
    centered = sims - sims.mean(-1,keepdim=True) - sims.mean(-2,keepdim=True) + mean_pair[...,None,None]
    energies = scale * (centered.reshape(qn,gn,16) @ weights)
    reference = energies.logsumexp(-1) - log(24)
    def log_bayes(indices):
        return energies[...,indices].logsumexp(-1) - log(len(indices)) - reference
    return {'cyclic':log_bayes(cyclic),'scrambled':log_bayes(scrambled),
            'mean_views':mean_pair,'aligned_views':sims.diagonal(dim1=-2,dim2=-1).mean(-1)}
