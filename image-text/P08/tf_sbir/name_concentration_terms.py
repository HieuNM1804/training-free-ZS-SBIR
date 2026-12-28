"""Exact centered-logit contributions from the four changes in the frozen sketch read."""

import torch
from torch.nn import functional as F

FACTORS = ("half", "patch", "reflection", "prior")
KEYS = tuple(f"part{i:02}" for i in range(16))


def centered(z):
    return z.double()-z.double().mean(1, keepdim=True)


def components(u, words, mass, total, values, reflected, prior):
    native = centered(100*(u@words.T))
    direction = F.normalize(values, dim=2)
    residual = direction-(mass[:, :, None]*direction).sum(1, keepdim=True)
    local = u[:, None]+total[:, :, None]*residual
    logprob = (100*(local@words.T)).log_softmax(dim=2)
    term = torch.logsumexp(mass.log()[:, :, None]+.5*logprob, dim=1)
    shift = centered(100*((reflected-u)@words.T))
    return native, torch.stack((-.5*native, centered(term)-.5*native, .5*shift, .5*centered(prior.log())))


def arms(native, parts):
    directions = [native+sum(parts[j] for j in range(4) if mask&(1<<j)) for mask in range(16)]
    z = torch.stack(directions)
    sd = z.square().mean(2).sqrt()
    term = (parts*(z[0]+z[-1])[None]).mean(2)/(sd[0]+sd[-1]).clamp_min(1e-20)
    assert (term.sum(0)-(sd[-1]-sd[0])).abs().max()<1e-10
    return z.softmax(2).float(), sd.T, term.T
