"""Predict a contested order from features insensitive to its native CLIP contrasts."""

from dataclasses import dataclass

import torch


def two_view_moments(left, right):
    if left.shape != right.shape or left.ndim != 2 or len(left) < 2:
        raise ValueError("The moments need two measurements of each reference photo")
    left, right = left.double(), right.double()
    center = (left.mean(0) + right.mean(0)) / 2
    x, y = left - center, right - center
    covariance = (x.T @ x + y.T @ y) / (2 * len(x))
    cross = (x.T @ y + y.T @ x) / (2 * len(x))
    return center, covariance, cross


def contest_axes(source, target):
    """Columns contain all independent drawing and photo contrasts of the selected words."""
    return torch.cat((source[:, 1:] - source[:, :1], target[:, 1:] - target[:, :1]), dim=1).mT


@dataclass
class ConditionalReader:
    center: torch.Tensor
    precision: torch.Tensor
    word_weights: torch.Tensor
    word_means: torch.Tensor

    @classmethod
    def from_moments(cls, center, covariance, cross_covariance, target_dictionary, ridge):
        scale = ridge * covariance.diagonal().mean()
        precision = torch.cholesky_inverse(torch.linalg.cholesky(
            covariance + scale * torch.eye(len(center), device=center.device, dtype=center.dtype)
        ))
        words = target_dictionary.double()
        return cls(center, precision, precision @ cross_covariance @ words.T, center @ words.T)

    def predict(self, x, words, axes=None):
        weights = self.word_weights.T[words].mT
        residual = x.double() - self.center
        if axes is not None:
            precision_axes = self.precision @ axes
            gram = axes.mT @ precision_axes
            adjustment = torch.linalg.solve(gram, axes.mT @ weights)
            weights = weights - precision_axes @ adjustment
        return (residual[:, None, :] @ weights).squeeze(1) + self.word_means[words]


def permute_report(probabilities, ids, forecast):
    """Only the identities receiving the original probabilities may change."""
    ordering = forecast.argsort(dim=1, descending=True, stable=True)
    dest = ids.gather(1, ordering)
    observed = probabilities.gather(1, ids)
    if not (observed[:, :-1] >= observed[:, 1:]).all():
        raise ValueError("The nominated words must be in their original probability order")
    return probabilities.scatter(1, dest, observed)
