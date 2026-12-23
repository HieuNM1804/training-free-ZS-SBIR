"""Select a public concept inventory by the facility-location objective."""

import torch


@torch.inference_mode()
def concept_cover(photo_logits, maximum=128):
    if photo_logits.ndim != 2 or maximum > photo_logits.shape[1]:
        raise ValueError('Expected an image by public-concept matrix')
    utility = photo_logits.double() - photo_logits.double().min(1, keepdim=True).values
    covered = torch.zeros(len(utility), dtype=utility.dtype, device=utility.device)
    available = torch.ones(utility.shape[1], dtype=torch.bool, device=utility.device)
    selected = []
    gains = []
    for _ in range(maximum):
        gain = (utility - covered[:, None]).clamp_min(0).sum(0)
        gain[~available] = -torch.inf
        index = int(gain.argmax())
        selected.append(index)
        gains.append(float(gain[index]))
        covered = torch.maximum(covered, utility[:, index])
        available[index] = False
    if any(b > a + 1e-7 for a, b in zip(gains, gains[1:])):
        raise ValueError('Greedy marginal gains should be nonincreasing')
    return selected, gains
