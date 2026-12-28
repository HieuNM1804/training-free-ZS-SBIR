"""Constrain structural credit *among agreements* instead of among all lexical draws."""


def weighted(independent, maximum, posterior):
    """P(agreement) from a specified P(shared mechanism | agreement).

    Mixtures are on two joint laws with identical marginals. Limit a zero
    overlap to zero. All softmax words in the experiment have positive mass.
    """
    import torch
    share = torch.where(maximum > 0, independent/maximum.clamp_min(torch.finfo(maximum.dtype).tiny), 0.)
    denominator = 1-posterior+posterior*share
    return torch.where(denominator > 0, independent/denominator.clamp_min(torch.finfo(maximum.dtype).tiny), maximum)
