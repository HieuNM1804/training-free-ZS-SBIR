"""Contrast the photo decision before and after the last patch write."""

import torch
from torch.nn import functional as F

from tf_sbir import patch_logit_evidence as evidence


MAPS = ("detail", "length", "raw", "share", "direction", "promoted", "prior",
        "drop", "drop_share", "drop_direction", "attention", "flip")
FIELDS = ("before", "after", "change", "new_gain", "old_gain", "drop_sum",
          "flip_count", "switch", "max_length", "drop_cosine")
VOTES = ("drawing", "photo", "drawing_win", "photo_win")


def detail(x):
    blocks = F.unfold(x, kernel_size=32, stride=32).reshape(len(x), 3, -1, 49)
    v = blocks.var(2, correction=0).mean(1).sqrt()
    return F.normalize(v-v.mean(1, keepdim=True), dim=1)*7


def split(contribution, weight):
    """Allocate the very same total by patch magnitude. Remainder sums to zero."""
    w = weight/weight.sum(1, keepdim=True).clamp_min(1e-30)
    share = contribution.sum(1, keepdim=True)*w
    return share, contribution-share


def compare(u0, u1, du, dropped, words, texture, attention):
    z0, z1 = [100*(u@words.T) for u in (u0, u1)]
    top = z1.argmax(1)
    first = z0.argmax(1)
    other = z0.scatter(1, top[:, None], -torch.inf).argmax(1)
    competitors = torch.stack((top, other), 1)
    change = (z1-z0).gather(1, competitors)
    start = z0.gather(1, competitors)
    end = z1.gather(1, competitors)
    new, old = (words[competitors]-words.mean(0)).unbind(1)
    axis = new-old

    def dot(x, y):
        return 100*(x*y[:, None, :]).sum(2)

    length = du.norm(dim=2)
    w = F.normalize(length, p=1, dim=1)
    plus, minus = dot(du, new), dot(du, old)
    raw = plus-minus
    share, direction = split(raw, length)
    _, gain = split(plus, length)
    _, loss = split(minus, length)
    delta = u1[:, None, :]-dropped
    drop = dot(delta, axis)
    allocated, remainder = split(drop, delta.norm(dim=2))
    flips = (dot(dropped, axis)<0).float()
    v = (u1-u0)*100
    # A separate score for every original patch. The deletion effects are nonadditive.
    before = start[:, 0]-start[:, 1]
    after = end[:, 0]-end[:, 1]
    shift = after-before
    assert torch.equal(first!=top, first==other)
    assert (shift-(change[:, 0]-change[:, 1])).abs().max()<5e-5
    err = torch.stack(((raw.sum(1)-shift).abs().max(),
                       (direction-gain+loss).abs().max(),
                       (plus.sum(1)-(v*new).sum(1)).abs().max(),
                       (minus.sum(1)-(v*old).sum(1)).abs().max()))
    out = torch.stack((texture, w, raw, share, direction, gain, loss, drop, allocated,
                       remainder, attention, flips), 1)
    levels = torch.stack((before, after, shift, plus.sum(1), minus.sum(1), drop.sum(1),
                          flips.sum(1), (top!=first).float(), w.max(1).values,
                          F.cosine_similarity(raw, drop, dim=1)), 1)
    return out, levels, competitors, err


def read(reader, pixels, words):
    """Measure the marginal effect of each site by omitting only its final CLS message."""
    last, vis = reader.blocks[-1], reader.visual
    values, mid = [], []
    hooks = (last.ln_1.register_forward_hook(lambda layer, x, z:values.append(z)),
             last.ln_2.register_forward_pre_hook(lambda layer, x:mid.append(x[0])))
    try:
        u0, u1, du, _, error = evidence.decompose(reader, pixels)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(values)==1 and len(mid)==2
    x = values[0].transpose(0, 1)
    a = last.attn
    n, t, width = x.shape
    h = a.num_heads
    d = width//h
    wq, wk, wv = a.in_proj_weight.chunk(3)
    bq, bk, _ = a.in_proj_bias.chunk(3)
    q = F.linear(x[:, :1], wq, bq).reshape(n, h, 1, d)
    key = F.linear(x, wk, bk).reshape(n, t, h, d).transpose(1, 2)
    prob = ((q@key.transpose(-1, -2))*d**-.5).softmax(-1)[:, :, 0, 1:]
    z = F.linear(x[:, 1:], wv).reshape(n, t-1, h, d)*prob.transpose(1, 2)[:, :, :, None]
    msg = F.linear(z.flatten(2), a.out_proj.weight)
    replay = (mid[0]+msg.sum(1)-mid[1]).abs().max()
    y = mid[1][:, None, :]-msg
    dropped = F.normalize(vis.ln_post(y+last.mlp(last.ln_2(y)))@vis.proj, dim=-1)
    out, levels, decisions, err = compare(u0, u1, du, dropped, words, detail(pixels), prob.mean(1))
    return out, levels, decisions, torch.cat((err, torch.stack((error, replay)))), u1


def votes(draw, photo, choices):
    """Score the two possible photo words with a sketch. No gallery statistics."""
    diff = [z[:, choices[:, 0]]-z[:, choices[:, 1]] for z in (draw, photo)]
    return (*diff, *[.5+.5*x.sign() for x in diff])
