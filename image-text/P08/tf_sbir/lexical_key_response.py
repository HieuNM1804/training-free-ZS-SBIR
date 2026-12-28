"""Transport lexical patch mass while preserving its original head marginals and logit mean."""

import torch
from torch.nn import functional as F

KEYS = ("native", "response", "prior", "mean", "full", "permuted", "inverse",
        "mass_only", "mean_only", "joint")


def reference(reader, seq):
    """Return the final queries and key maps of the current batch (no ground truth)."""
    block = reader.blocks[-1]
    att = block.attn
    z = block.ln_1(seq).transpose(0, 1)
    n, sites, width = z.shape
    h = att.num_heads
    wq, wk, _ = att.in_proj_weight.chunk(3)
    q = F.linear(z[:, 0], wq, att.in_proj_bias.chunk(3)[0]).reshape(n, h, width//h)
    k = F.linear(z, wk).reshape(n, sites, h, width//h).transpose(1, 2)
    return q, k


def logits(q, k, bank, start):
    """Conditional head responsibility for each site and a decomposition of log ratios."""
    avg, kref = (t.double() for t in bank)
    k, q = k.double(), q.double()
    scale = k.shape[-1]**-.5
    def apply(keys, query):
        return (keys @ query.unsqueeze(-1)).squeeze(-1)*scale
    alpha = apply(k, q).softmax(-1)[:, :, 1:]
    responsibility = alpha/alpha.sum(1, keepdim=True).clamp_min(1e-100)
    k = k[:, :, 1:]
    k = k-k.mean(2, keepdim=True)
    kref = kref-kref.mean(1, keepdim=True)
    m = start.double()-avg
    prior = apply(kref, m).expand_as(alpha)
    response = apply(k-kref, m)
    mean = apply(k, m)
    full = apply(k, start.double()-q)
    order = torch.randperm(k.shape[2], generator=torch.Generator().manual_seed(42)).to(k.device)
    return responsibility, dict(response=response, prior=prior, mean=mean, full=full,
                                permuted=response[:, :, order], inverse=-response)


def tilt(joint, response, keep_heads=True):
    """Exact KL tilt of positions conditional on each head. Zero entries stay zero."""
    dims = (-1,) if keep_heads else (-2, -1)
    t = joint*(response-response.amax(dim=dims, keepdim=True)).exp()
    return t*joint.sum(dim=dims, keepdim=True)/t.sum(dim=dims, keepdim=True).clamp_min(1e-100)


def transport(native, reflected, prior, mass, total, values, words, responsibility, changes):
    joint = mass.double()[:, None, :]*responsibility
    h = joint.sum(2)
    deviations, outputs = [], {}
    shifts = {"native": joint}
    for name, field in changes.items():
        shifts[name] = tilt(joint, field)
    head_err = torch.stack([(x.sum(2)-h).abs().max() for x in shifts.values()]).amax()
    shifts["joint"] = tilt(joint, changes["response"], keep_heads=False)
    directions = F.normalize(values, dim=2)
    def center(a):
        return (a[:, :, None]*directions).sum(1, keepdim=True)
    shift = 100*((reflected-native) @ words.T)
    multiplier = ((shift-shift.max(1, keepdim=True).values).exp()*prior).sqrt()
    old = center(mass)
    errors = []
    for name in KEYS:
        x = shifts["response" if name in ("mass_only", "mean_only") else name]
        a = x.sum(1).float()
        mu = old if name == "mass_only" else center(a)
        a = mass if name == "mean_only" else a
        local = native[:, None, :]+total[:, :, None]*(directions-mu)
        drift = (a[:, :, None]*local).sum(1)-native
        if name not in ("mass_only", "mean_only"):
            errors.append(drift.abs().max())
        votes = (100*(local @ words.T)).softmax(-1)
        support = (a[:, :, None]*votes.sqrt()).sum(1)
        out = F.normalize(support*multiplier, p=1, dim=1)
        outputs[name] = out
        p = outputs["native"]
        deviations.append(torch.stack(((a-mass).abs().sum(1)/2, (out-p).abs().sum(1)/2,
                                       drift.norm(dim=1), (out.argmax(1)!=p.argmax(1)).float(),
                                       (x.sum(2)-h).abs().sum(1)/2), dim=1))
    err = torch.stack((head_err, (joint.sum(1)-mass).abs().max(), torch.stack(errors).amax(),
                       (changes["response"]+changes["prior"]-changes["mean"]).abs().max()))
    return outputs, torch.stack(deviations, dim=1), err
