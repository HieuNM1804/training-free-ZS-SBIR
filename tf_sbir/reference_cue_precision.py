"""Estimate a common signal from correlated frozen retrieval cues observed on fixed reference photos."""

import torch


def standardized(reference, candidates):
    center = reference.mean(2, keepdim=True)
    scale = reference.std(2, unbiased=False, keepdim=True).clamp_min(1e-9)
    return (reference - center) / scale, (candidates - center) / scale, center, scale


def precision_weights(z, shift):
    n = z.shape[2]
    correlation = z.double() @ z.double().transpose(1, 2) / n
    # One independent reference observation gives the correlation matrix full rank.
    eye = torch.eye(z.shape[1], device=z.device, dtype=torch.float64)
    matrix = (n * correlation + eye) / (n + 1)
    w = torch.linalg.solve(matrix, shift.double()[:, :, None])[:, :, 0]
    # The scale is query-specific and has no effect on candidate ranking.
    return (w / w.abs().sum(1, keepdim=True).clamp_min(1e-20)).float()


def scores(anchor, gallery, self_word):
    z, x, mu, sd = standardized(anchor, gallery)
    ones = torch.ones_like(x[:, :, 0])
    w = precision_weights(z, ones)
    shuffled = torch.stack((z[:, 0].roll(971, 1), z[:, 1], z[:, 2]), dim=1)
    null = precision_weights(shuffled, ones)
    ideal = torch.stack((self_word, ones[:, 1], ones[:, 2]), 1)
    upper = precision_weights(z, ((ideal - mu[:, :, 0]) / sd[:, :, 0]).clamp_min(0))
    def dot(weight):
        return (weight[:, :, None] * x).sum(1)
    ref_geom = anchor[:, 1:].mean(1, keepdim=True)
    _, g, _, _ = standardized(ref_geom, gallery[:, 1:].mean(1, keepdim=True))
    return {"gls": dot(w), "shuffled": dot(null), "ideal": dot(upper), "equal": x.mean(1),
            "two_groups": (x[:, 0] + g[:, 0]) / 2, "word_only": x[:, 0],
            "word_visual": x[:, (0, 2)].mean(1), "word_b1": x[:, :2].mean(1)}, w, upper


def bounded(x):
    # KD-SBIR expects a cosine in [-1,1]. Keep the exact ordering before its clamp.
    d = x.double()
    return (d / (1 + d.abs())).float()
