"""Score exact text agreement relative to a text-only model of confusable mismatches."""
import torch
from torch.nn.functional import normalize


def mismatch_coupling(source_text, target_text, clip_scale):
    """Uniform text marginals, with distinct words coupled by their CLIP affinities."""
    score = clip_scale * (normalize(source_text.double(), dim=-1) @ normalize(target_text.double(), dim=-1).T)
    score.fill_diagonal_(-torch.inf)
    kernel = (score - score.max()).exp()
    for step in range(4096):
        kernel /= kernel.sum(1, keepdim=True)
        kernel /= kernel.sum(0, keepdim=True)
        if step % 32 == 31 and float((kernel.sum(1) - 1).abs().max()) < 1e-10:
            break
    error = max(float((kernel.sum(axis) - 1).abs().max()) for axis in (0, 1))
    assert error < 1e-9, (step + 1, error)
    assert torch.count_nonzero(kernel.diag()) == 0
    assert torch.all(kernel[~torch.eye(len(kernel), device=kernel.device, dtype=torch.bool)] > 0)
    return kernel, dict(balance_error=error, iterations=step + 1,
                        effective_alternatives=float((1 / kernel.square().sum(1)).mean()))


def uniform_tail_posterior(probabilities, top_indices):
    top = probabilities.gather(1, top_indices)
    tail_mass = 1 - top.sum(1, keepdim=True)
    uniform = (tail_mass / (probabilities.shape[-1] - top_indices.shape[-1])).expand_as(probabilities).clone()
    return uniform.scatter_(1, top_indices, top)


def score_probabilities(sketch, photo, alternative, permuted_alternative):
    overlap = sketch @ photo.T
    rival = sketch @ alternative.T
    permuted_rival = sketch @ permuted_alternative.T
    return dict(overlap=overlap, matched_mismatch=overlap.log() - rival.log(),
                permuted_mismatch=overlap.log() - permuted_rival.log())
