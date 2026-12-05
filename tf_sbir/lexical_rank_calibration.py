"""Keep every word identity in place while calibrating the evidence between adjacent ranks."""

import torch


def profile(anchor_p):
    mass = anchor_p.double().sort(dim=1, descending=True).values
    logp = mass.clamp_min(1e-40).log()
    gaps = logp[:, :-1] - logp[:, 1:]
    return {"mass": mass.mean(0).float(), "gap": gaps.mean(0).float(), "variance": gaps.var(0, unbiased=False).float()}


def restore(order, sorted_p):
    return torch.zeros_like(sorted_p).scatter_(1, order, sorted_p)


def from_gaps(gaps):
    scores = gaps.flip((1,)).cumsum(1).flip((1,))
    return torch.cat((scores, torch.zeros_like(scores[:, :1])), dim=1).softmax(1)


def equal_entropy(p, other):
    logits = p.clamp_min(1e-38).log()
    target = -(other * other.clamp_min(1e-38).log()).sum(1, keepdim=True)
    lo, hi = torch.zeros_like(target), torch.full_like(target, 128.)
    for _ in range(25):
        mid = (lo + hi) / 2
        lp = (mid * logits).log_softmax(1)
        h = -(lp.exp() * lp).sum(1, keepdim=True)
        lo = torch.where(h > target, mid, lo)
        hi = torch.where(h > target, hi, mid)
    return (.5 * (lo + hi) * logits).softmax(1)


def gap_noise(parts, words, order, mass, mean):
    local = 100 * (parts @ words.T)
    local = local.gather(2, order[:, None, :].expand(-1, parts.shape[1], -1))
    adjacent = local[:, :, :-1] - local[:, :, 1:]
    centered = adjacent - (mass[:, :, None] * adjacent).sum(1, keepdim=True)
    weights = mass.square() / (1 - mass.square().sum(1, keepdim=True)).clamp_min(1e-8) if mean else mass
    return (weights[:, :, None] * centered.square()).sum(1)


def read(p, parts, mass, words, reference, settings, controls):
    sorted_p, order = p.sort(dim=1, descending=True, stable=True)
    logits = sorted_p.clamp_min(1e-38).log()
    current = logits[:, :-1] - logits[:, 1:]
    output = {"native": p,
              "fixed_mass": restore(order, reference["mass"][None].expand_as(p)),
              "fixed_gap": restore(order, from_gaps(reference["gap"][None]).expand_as(p))}
    for scale in {n.split("_")[0] for n in settings}:
        use_mean = scale == "mean"
        noise = gap_noise(parts, words, order, mass, use_mean)
        wrong = gap_noise(parts.roll(137, 2), words, order, mass, use_mean) if controls else None
        for name in [n for n in settings if n.split("_")[0] == scale]:
            k = int(name.split("_")[1])
            pool = {"": noise, "_shuffled": wrong} if controls else {"": noise}
            for suffix, u in pool.items():
                signal = reference["variance"][:k - 1]
                gain = signal / (signal + u[:, :k - 1]).clamp_min(1e-20)
                observed = current[:, :k - 1]
                updated = gain * observed + (1 - gain) * reference["gap"][:k - 1]
                assert updated.min() >= 0
                if k == p.shape[1]:
                    value = from_gaps(updated)
                else:
                    top_mass = sorted_p[:, :k].sum(1, keepdim=True)
                    value = sorted_p.clone()
                    value[:, :k] = top_mass * from_gaps(updated)
                    # Preserve the boundary order too. Water-fill above the unchanged (k+1)th mass.
                    floor = sorted_p[:, k:k + 1]
                    head = (value[:, :k] - floor).clamp_min(0)
                    value[:, :k] = floor + (top_mass - k * floor).clamp_min(0) * head / head.sum(1, keepdim=True).clamp_min(1e-25)
                assert (value[:, 1:] - value[:, :-1]).max() < 4e-7 and (value.sum(1) - 1).abs().max() < 4e-6
                output[name + suffix] = restore(order, value)
            if controls:
                output[name + "_entropy"] = equal_entropy(p, output[name])
    return output
