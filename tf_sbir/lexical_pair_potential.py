"""Project pair-specific blind forecasts onto a consistent whole-vocabulary report."""

import torch


def complete_potential(reader, drawing, photo, rotation=None, blind=True):
    source = drawing.double()
    target = photo.double()
    n, dim = source.shape
    assert target.shape == (n, dim)
    response = reader.word_weights.T.contiguous()
    if not blind:
        return response - response.mean(0), {"cycle_fraction":0., "max_forbidden_response":None}
    if rotation is not None:
        source, target = source @ rotation.T, target @ rotation.T
    ks, kt = source @ reader.precision, target @ reader.precision
    sums = torch.zeros_like(response)
    total = torch.zeros((),device=source.device,dtype=source.dtype)
    leak = torch.zeros_like(total)
    # A row per first word gives a stable, fixed accumulation order without index_add atomics.
    for i in range(n-1):
        u, v = source[i]-source[i+1:], target[i]-target[i+1:]
        ku, kv = ks[i]-ks[i+1:], kt[i]-kt[i+1:]
        base = response[i]-response[i+1:]
        aa,ab,bb = (u*ku).sum(1),(u*kv).sum(1),(v*kv).sum(1)
        a0,b0 = (u*base).sum(1),(v*base).sum(1)
        det = aa*bb-ab.square()
        regular = det > 1e-12*(aa*bb)
        safe = torch.where(regular,det,torch.ones_like(det))
        alpha,beta = (bb*a0-ab*b0)/safe,(aa*b0-ab*a0)/safe
        if not regular.all():
            gram = torch.stack((aa,ab,ab,bb),dim=1).reshape(-1,2,2)[~regular]
            rhs = torch.stack((a0,b0),dim=1)[~regular]
            sol = (torch.linalg.pinv(gram,hermitian=True) @ rhs[:,:,None]).squeeze(2)
            alpha[~regular],beta[~regular] = sol[:,0],sol[:,1]
        w = base-alpha[:,None]*ku-beta[:,None]*kv
        leak = torch.maximum(leak,torch.maximum((w*u).sum(1).abs().max(),(w*v).sum(1).abs().max()))
        sums[i] += w.sum(0)
        sums[i+1:] -= w
        total += w.square().sum()
    potential = sums / n
    if potential.sum(0).abs().max()>1e-10 or leak>1e-9:
        raise ValueError("Invalid zero-mean solution or a non-blind direct comparison")
    gradient_energy = n*potential.square().sum()
    cyclic = float(1-gradient_energy/total)
    if not (-1e-11<=cyclic<=1+1e-11):
        raise ValueError("Invalid orthogonal energy decomposition")
    return potential, {"cycle_fraction":cyclic,"max_forbidden_response":float(leak),
                       "local_weight_energy":float(total),"potential_weight_energy":float(gradient_energy)}


def entropy_temperature(logits, target_entropy):
    def mean_entropy(multiplier):
        log_prob = (logits * multiplier).log_softmax(1)
        return -(log_prob.exp()*log_prob).sum(1).mean().item()
    low, high = 0., 1.
    while mean_entropy(high)>target_entropy:
        high *= 2
        if high > 1024:
            raise ValueError("Could not match the raw gallery entropy")
    for _ in range(30):
        mid = (low+high)/2
        if mean_entropy(mid)>target_entropy:
            low = mid
        else:
            high = mid
    return (low+high)/2
