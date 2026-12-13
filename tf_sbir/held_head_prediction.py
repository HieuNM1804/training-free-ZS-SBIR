"""Cross-head prediction using only the other heads and a fixed seen-photo memory."""

import math

import torch
from torch.nn import functional as F


class HeldHead:
    def __init__(self, references):
        self.count, self.heads, self.dim = references.shape
        self.mean = references.mean(0)
        self.residual = (references - self.mean).transpose(0, 1).contiguous()
        self.context = F.normalize(self.residual, dim=2)
        self.temperature = math.sqrt(self.dim / (self.heads - 1))

    def predict(self, x, controls=True):
        z = F.normalize(x - self.mean, dim=2)
        scores = z.transpose(0, 1) @ self.context.transpose(1, 2)
        # A zero diagonal excludes the target activation even in floating point.
        others = 1 - torch.eye(self.heads, device=x.device, dtype=x.dtype)
        logits = (others @ scores.flatten(1)).reshape_as(scores) * self.temperature
        weights = logits.softmax(dim=2)
        predicted = {"held": (weights @ self.residual).transpose(0, 1)}
        if controls:
            predicted["permuted"] = (weights @ self.residual.roll(971, 1)).transpose(0, 1)
            all_heads = scores.sum(0) * math.sqrt(self.dim / self.heads)
            predicted["included"] = (all_heads.softmax(1) @ self.residual).transpose(0, 1)
        return predicted

    def verify(self, x):
        original = self.predict(x, False)["held"]
        worst = 0.
        for j in range(self.heads):
            replaced = x.clone()
            replaced[:, j] = 7 * x[:, j].roll(13, 1)
            estimate = self.predict(replaced, False)["held"]
            worst = max(worst, float((estimate[:, j] - original[:, j]).abs().max()))
        if worst > 1e-6:
            raise RuntimeError("A held-out head changed its own prediction")
        return worst
