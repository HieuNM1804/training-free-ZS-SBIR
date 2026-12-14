"""Interpret word-level differences in the actual residual stream of a frozen CLIP."""

import torch
from torch.nn import functional as F


def alternatives(p, word):
    q = p.double()
    q = q / q.sum(1, keepdim=True)
    mask = F.one_hot(word, q.shape[1]).bool()
    z = q.masked_fill(mask, 0.)
    other = z.sum(1)
    keep = q.gather(1, word[:, None])[:, 0]
    if (other <= 0).any() or (keep <= 0).any():
        raise ValueError("Word and alternatives need nonzero support")
    return keep.log() - other.log(), z / other[:, None]


def evidence(p, word, parts, photo, patch, b1, source, target):
    """Reports from one sketch. The paired photo is a separate diagnostic endpoint."""
    logodds, q = alternatives(p, word)
    logits = parts.double() @ source.double().T * 100
    native = logits.sum(1)
    idx = torch.arange(len(word), device=p.device)
    centered = logits[idx, :, word] - logits.mean(-1)
    gap = logits[idx, :, word] - (logits * q[:, None]).sum(2)
    other_entropy = -torch.special.xlogy(q, q).sum(1)
    raw_odds, raw_q = alternatives(native.softmax(1), word)
    raw_ent = -torch.special.xlogy(raw_q, raw_q).sum(1)
    raw_margin = native[idx, word] - (native * raw_q).sum(1)
    err = (raw_odds + raw_ent - raw_margin).abs().max()

    def relative(v):
        return v[idx, word] - v.mean(1)

    def context(atoms):
        z = F.normalize(atoms.double() - atoms.double().mean(0), dim=1)
        return ((q @ z) * z[word]).sum(1)

    u = parts.double().sum(1)
    shift = relative(100 * (u @ (target - source).double().T))
    patch_support = relative(100 * (patch.double() @ source.double().T))
    migrated = relative(100 * (u @ target.double().T))
    b1_log = b1.double().log()
    original = relative(native)
    target_native = photo.double() @ target.double().T * 100
    trajectory = {"odds": logodds, "alternative_entropy": other_entropy,
                  "peak_alternative": q.max(1).values, "native_odds": raw_odds,
                  "native_support": original, "native_alternative": original - gap.sum(1),
                  "support_gap": gap.sum(1), "b1_support": relative(b1_log),
                  "photo_prompt": migrated, "prompt_change": shift,
                  "patch_support": patch_support, "text_context_sketch": context(source),
                  "text_context_photo": context(target), "absolute_logit": native[idx, word],
                  "largest_rival": native.masked_fill(F.one_hot(word, p.shape[1]).bool(), -torch.inf).max(1).values,
                  "source_photo_support": relative(target_native),
                  "source_photo_log_p": target_native.log_softmax(1)[idx, word]}
    return trajectory, centered, gap, err
