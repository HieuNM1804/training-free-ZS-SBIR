"""Within-class choice overlap across *different* source photographs, after scoring."""

import torch
from torch.nn import functional as F


SELECTORS = ("native", "word", "geometry", "locked")
PATHS = ("together", "photo", "sketch")
STAGES = ("input",)+tuple(f"{name}{index}" for index in range(1, 13)
                          for name in ("attn", "mlp"))
METRICS = ("repeat", *SELECTORS, "source_top", "win", "chosen_A", "donor_source", "same_locked")
PROFILES = ("A", "sd", "top_gap")


def weights(table, k):
    """Fractional boundary ties keep every row and total inclusion mass k."""
    if not 0<k<table.shape[1]:
        raise ValueError("Window must be smaller than the class")
    cut = table.topk(k, dim=1).values[:, -1:]
    more = table>cut
    tied = table==cut
    return more.double()+tied*((k-more.sum(1, keepdim=True)).double()/tied.sum(1, keepdim=True))


def donors(p, src):
    """For each query, sum preferences of all other-source drawings in its class."""
    _, ids = src.unique(return_inverse=True)
    group = torch.index_add(torch.zeros_like(p), 0, ids, p)
    return p.sum(0, keepdim=True)-group[ids]


def overlap(p, donor_totals, sizes, k):
    """Mean over ordered pairs of distinct sources. Different drawings retain multiplicity."""
    base = k/p.shape[1]
    return ((p*donor_totals).sum()/(k*sizes.sum())-base)/(1-base)


def levels(v, words):
    """The constant input state and the 24 true sublayer outputs share the final lens."""
    z = 100*(v@words.T).double()
    a = z.softmax(-1).sqrt().sum(-1)/z.shape[-1]**.5
    sd = z.std(-1, correction=0)
    top = z.topk(2, dim=-1).values
    return torch.stack((a, sd, top[..., 0]-top[..., 1]), -1)


def trace(encoder, pixels, role, filters, read):
    """Record the real path, skip the reader's reference and reflection passes."""
    states, mid, out, visual = [], [], [], []
    reader = encoder.reader
    def before(module, inputs):
        if len(inputs[0])==50:  # Ignore the extra 49-patch call from the static filter.
            states.append(inputs[0][0])
    hooks = [layer.ln_1.register_forward_pre_hook(before) for layer in reader.blocks]
    hooks += [layer.ln_2.register_forward_pre_hook(before) for layer in reader.blocks[:-1]]
    hooks += [reader.blocks[-1].ln_2.register_forward_pre_hook(lambda l, x:mid.append(x[0])),
              reader.visual.ln_post.register_forward_pre_hook(lambda l, x:out.append(x[0])),
              reader.blocks[-2].register_forward_hook(lambda l, x, y:visual.append(read(reader, y[1:], filters)))]
    try:
        info = encoder.encode(pixels, role)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(states)==23 and len(mid)==4 and len(out)==7 and len(visual)==1
    info["visual"] = visual[0]
    # mid[0], out[0] omit patch messages. The later calls belong to routes.candidate.
    assert (mid[1]-mid[2]).abs().max()<1e-5 and (out[1]-out[5]).abs().max()<1e-4
    states = torch.stack((*states, mid[1], out[1]), 1)
    v = reader.visual
    info["trace"] = F.normalize(v.ln_post(states)@v.proj, dim=-1)
    return info


def audit(tables, q, g, profiles, src, k):
    """All arguments already restricted to one class for post-ranking measurement."""
    sizes = len(src)-torch.bincount(src)[src]
    assert sizes.min()>0
    selected = [weights(s, k) for s in tables]
    other = [donors(p, src) for p in selected]
    final_A = profiles[:, -1, 0]
    def one(s, p=None, d=None):
        if p is None:
            p = weights(s, k)
            d = donors(p, src)
        own = s.gather(1, src[:, None])
        win = ((s<own).sum(1)+.5*((s==own).sum(1)-1)).double()/(s.shape[1]-1)
        inclusion = p.gather(1, src[:, None])
        donor_source = (d.gather(1, src[:, None])[:, 0]/sizes).mean()
        same = overlap(p, selected[-1], torch.ones_like(sizes), k)
        a = (p@final_A).mean()/k-final_A.mean()
        return torch.stack((overlap(p, d, sizes, k),
                            *(overlap(p, y, sizes, k) for y in other),
                            inclusion.mean(), win.mean(), a, donor_source, same))
    fixed = torch.stack([one(*x) for x in zip(tables, selected, other, strict=True)])
    # As a diagnostic, compare layer scores on the same set of already encoded
    # photo indices. No mask or source identity enters a representation or pair score.
    history = []
    for i in range(q.shape[1]):
        y = []
        for u, v in ((q[:, i], g[:, i]), (q[:, -1], g[:, i]), (q[:, i], g[:, -1])):
            s = u.contiguous()@v.contiguous().T
            if i==0 and len(y)<2:
                # Mathematically identical zero-depth photos, independent of GEMM tiling.
                assert (s-s[:, :1]).abs().max()<1e-5
                s = s[:, :1].expand_as(s)
            if i==0 and len(y)==2:
                assert (s-s[:1]).abs().max()<1e-5
                s = s[:1].expand_as(s)
            y.append(one(s))
        history.append(torch.stack(y))
    exposure = torch.stack([torch.einsum("n,nsd->sd", p.mean(0)/k-1/p.shape[1], profiles)
                            for p in selected])
    return torch.stack(history), fixed, exposure, sizes.sum()
