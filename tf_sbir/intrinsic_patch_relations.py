"""Compare intrinsic patch relations through a balanced entropic coupling."""
import math
import torch


def sinkhorn(log_kernel, iterations=40):
    count = log_kernel.shape[-1]
    log_mass = -math.log(count)
    row = torch.zeros_like(log_kernel[..., 0])
    column = torch.zeros_like(row)
    for _ in range(iterations):
        row = log_mass - (log_kernel + column[..., None, :]).logsumexp(-1)
        column = log_mass - (log_kernel + row[..., :, None]).logsumexp(-2)
    plan = (log_kernel + row[..., :, None] + column[..., None, :]).exp()
    target = 1 / count
    plan *= (target / plan.sum(-1).clamp_min(1e-20)).clamp(max=1)[..., :, None]
    plan *= (target / plan.sum(-2).clamp_min(1e-20)).clamp(max=1)[..., None, :]
    row_deficit = (target - plan.sum(-1)).clamp_min(0)
    column_deficit = (target - plan.sum(-2)).clamp_min(0)
    missing = row_deficit.sum(-1, keepdim=True).clamp_min(1e-20)
    plan += row_deficit[..., :, None] * column_deficit[..., None, :] / missing[..., None]
    return plan


def relation_score(left, right, entropy=.05, iterations=20):
    count = left.shape[-1]
    plan = torch.full_like(left, 1 / count**2)
    for _ in range(iterations):
        interaction = left @ plan @ right.transpose(-1, -2)
        plan = sinkhorn(2 * interaction / entropy)
    interaction = left @ plan @ right.transpose(-1, -2)
    constant = left.square().mean((-1, -2)) + right.square().mean((-1, -2))
    distortion = constant - 2 * (interaction * plan).sum((-1, -2))
    residual = (plan.sum(-1) - 1 / count).abs().amax()
    residual = torch.maximum(residual, (plan.sum(-2) - 1 / count).abs().amax())
    if not torch.isfinite(distortion).all():
        raise ValueError('Nonfinite relational distortion')
    if residual > 1e-6:
        raise ValueError(f'Invalid coupling marginal residual {float(residual)}')
    return -distortion, float(residual)


def relations(tokens):
    patches = tokens[:, 1:].float()
    patches -= patches.mean(1, keepdim=True)
    patches = torch.nn.functional.normalize(patches, dim=-1)
    distances = (1 - patches @ patches.transpose(-1, -2)).clamp_min(0)
    distances.diagonal(dim1=-2, dim2=-1).zero_()
    return distances
