"""Change a two-proposal decision only on disagreements between visual and text witnesses."""

import torch
from torch.nn import functional as F

from tf_sbir.visual_word_choice import choice, reference

KEYS = ("original", "discord", "reverse", "visual", "text_loss", "difference",
        "shuffle", "matched_visual", "matched_text_loss", "matched_shuffle")


def matched(p, other, target):
    """Move toward a counterfactual by the same total variation, stopping at its endpoint."""
    dist = lambda x: (x-p).abs().sum(1, keepdim=True)
    t = (dist(target)/dist(other).clamp_min(1e-200)).clamp(max=1.)
    return p+t*(other-p)


def intervene(p, y, visual, text):
    q = F.normalize(p.double(), dim=1, p=1)
    cond = reference(y)
    win, a = choice(q, cond, visual)
    language, b = choice(q, cond, text)
    reverse = 2*q-language
    # Ties between proposals are paid half. Retain the first lexeme with
    # probability (1 + visual preference - language preference)/2.
    discord = q*(1+(a-b))
    opposite = q*(1-(a-b))
    gen = torch.Generator().manual_seed(42)
    order = torch.randperm(len(y), generator=gen).to(p.device)
    shuffled = choice(q, cond, visual[:, order])[0]
    shuffle_control = (shuffled+reverse)/2
    events = dict(original=q, discord=discord, reverse=opposite, visual=win, text_loss=reverse,
                  difference=choice(q, cond, visual-text)[0], shuffle=shuffle_control,
                  matched_visual=matched(q, win, discord), matched_text_loss=matched(q, reverse, discord),
                  matched_shuffle=matched(q, shuffle_control, discord))
    stack = torch.stack(list(events.values()), 1)
    lower, upper = q[:, None].square(), 2*q[:, None]-q[:, None].square()
    errors = torch.stack(((stack.sum(2)-1.).abs().max(), (lower-stack).clamp_min(0).max(),
                          (stack-upper).clamp_min(0).max(), (discord-(win+reverse)/2).abs().max(),
                          (opposite+discord-2*q).abs().max()))
    totals = (stack-q[:, None, :]).abs().sum(2)/2
    changes = stack.argmax(2)!=q.argmax(1, keepdim=True)
    return ({k:t.float() for k,t in events.items()}, (a-b),
            torch.stack((totals, changes.double()), 2), errors)
