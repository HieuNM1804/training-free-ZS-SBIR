"""Transfer the empirical spread, apex gap, remaining shape and rank of a single sketch."""

import torch

from tf_sbir.name_concentration_origin import FACTORS as BASE, split

FACTORS = (*BASE, "order")
KEYS = tuple(f"arm{x:02}" for x in range(16))


def hybrids(native, locked):
    """All choices share the image, vocabulary, prompt and frozen inference graph."""
    x = (native.double(), locked.double().log())
    rank = [torch.argsort(z, dim=1, descending=True, stable=True) for z in x]
    pieces = [split(z) for z in x]
    mass = []
    for mask in range(8):
        scale, gap, other = [pieces[(mask>>j)&1][j] for j in range(3)]
        z = torch.cat((gap, other), dim=1)
        mass.append((z*(scale/z.std(1, correction=0, keepdim=True))).softmax(1))
    values = torch.stack(mass)
    result = torch.cat([torch.empty_like(values).scatter_(2, r.expand_as(values), values)
                        for r in rank])
    assert (result[0]-x[0].softmax(1)).abs().max()<1e-10
    assert (result[-1]-locked).abs().max()<1e-6
    assert result.isfinite().all() and (result.sum(2)-1).abs().max()<1e-10
    return result.float()
