"""Integrate a shared latent inlier rate over the existing head likelihood ratios."""
import math
import torch

def integrated_evidence(log_ratios):
    count = log_ratios.shape[1]
    batch, _, subjects = log_ratios.shape
    coefficients = torch.full((batch, count + 1, subjects), -torch.inf,
                              dtype=log_ratios.dtype, device=log_ratios.device)
    coefficients[:, 0] = 0
    for index in range(count):
        old = coefficients[:, :index + 1].clone()
        coefficients[:, 1:index + 2] = torch.logaddexp(
            coefficients[:, 1:index + 2], old + log_ratios[:, index, None])
    weights = torch.tensor([-math.log(math.comb(count, k)) - math.log(count + 1)
                            for k in range(count + 1)], device=log_ratios.device,
                           dtype=log_ratios.dtype)
    return (coefficients + weights[None, :, None]).logsumexp(1)
