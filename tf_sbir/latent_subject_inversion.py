"""Invert fixed categorical reporting channels with simplex-constrained EM."""

import torch


def invert_channels(observations, channels, prior, iterations=(1, 8, 32, 128)):
    """Infer one subject mixture per independent observation without updating channels."""
    if len(observations) != len(channels):
        raise ValueError('Every observation needs its corresponding channel')
    mixture = prior.expand(len(observations[0]), -1).clone()
    snapshots = {}
    diagnostics = []
    previous = None
    for step in range(1, max(iterations) + 1):
        update = torch.zeros_like(mixture)
        for observed, channel in zip(observations, channels, strict=True):
            prediction = mixture @ channel
            update += (observed / prediction.clamp_min(1e-20)) @ channel.T
        mixture *= update / len(channels)
        mixture /= mixture.sum(1, keepdim=True)
        if step in iterations:
            loss = sum(-(observed * (mixture @ channel).clamp_min(1e-20).log()).sum(1)
                       for observed, channel in zip(observations, channels, strict=True))
            if previous is not None and (loss > previous + 1e-5).any():
                raise ValueError('Reporting-channel objective increased')
            if not torch.isfinite(mixture).all():
                raise ValueError('Nonfinite mixture')
            snapshots[step] = mixture.clone()
            diagnostics.append({'iteration': step, 'mean_cross_entropy': float(loss.mean())})
            previous = loss
    return snapshots, diagnostics
