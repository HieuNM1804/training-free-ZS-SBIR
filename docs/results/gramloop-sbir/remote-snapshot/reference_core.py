"""Tensor-only primitives for the GramLoop method in arXiv:2608.29113."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def resolve_valid_patch_mask(
    valid_patch_mask: Tensor | None,
    *,
    batch_size: int,
    patch_count: int,
    device: torch.device,
) -> Tensor:
    """Return a boolean ``[B, N]`` mask; ordinary image batches are all valid."""

    if valid_patch_mask is None:
        return torch.ones((batch_size, patch_count), dtype=torch.bool, device=device)
    if valid_patch_mask.device != device:
        raise ValueError("valid_patch_mask must be on the patch-token device")
    if valid_patch_mask.dtype != torch.bool:
        raise ValueError("valid_patch_mask must have dtype bool")
    mask = valid_patch_mask.reshape(batch_size, -1)
    if mask.shape != (batch_size, patch_count):
        raise ValueError(
            f"valid_patch_mask must contain {patch_count} patches per image, "
            f"got {tuple(mask.shape)}"
        )
    return mask


def _normalized_patch_features(patch_tokens: Tensor, epsilon: float) -> Tensor:
    patch_tokens = patch_tokens.float()
    return patch_tokens / patch_tokens.norm(dim=-1, keepdim=True).clamp_min(epsilon)


def global_cosine_gram_mse_drift(
    proposal_patch_tokens: Tensor,
    anchor_patch_tokens: Tensor,
    *,
    valid_patch_mask: Tensor | None = None,
    epsilon: float = 1.0e-6,
) -> tuple[Tensor, Tensor]:
    """Compute Eq. (6): per-patch MSE between exact global cosine-Gram rows.

    Gram construction and drift reduction are always float32. The returned mask
    has shape ``[B, N]``; invalid patches neither form rows nor reference columns.
    """

    if proposal_patch_tokens.ndim != 3:
        raise ValueError("proposal_patch_tokens must have shape [B, N, C]")
    if proposal_patch_tokens.shape != anchor_patch_tokens.shape:
        raise ValueError("proposal_patch_tokens and anchor_patch_tokens must have equal shapes")
    if proposal_patch_tokens.device != anchor_patch_tokens.device:
        raise ValueError("proposal_patch_tokens and anchor_patch_tokens must share a device")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    batch_size, patch_count, _ = proposal_patch_tokens.shape
    valid = resolve_valid_patch_mask(
        valid_patch_mask,
        batch_size=batch_size,
        patch_count=patch_count,
        device=proposal_patch_tokens.device,
    )
    proposal = _normalized_patch_features(proposal_patch_tokens, epsilon)
    anchor = _normalized_patch_features(anchor_patch_tokens, epsilon)
    drift = torch.zeros(
        (batch_size, patch_count), dtype=torch.float32, device=proposal_patch_tokens.device
    )
    for batch_index in range(batch_size):
        indices = valid[batch_index].nonzero(as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        proposal_valid = proposal[batch_index].index_select(0, indices)
        anchor_valid = anchor[batch_index].index_select(0, indices)
        with torch.autocast(device_type=proposal.device.type, enabled=False):
            proposal_gram = proposal_valid @ proposal_valid.transpose(0, 1)
            anchor_gram = anchor_valid @ anchor_valid.transpose(0, 1)
            row_mse = (proposal_gram - anchor_gram).square().mean(dim=-1)
        drift[batch_index].index_copy_(0, indices, row_mse)
    return drift, valid


def median_exponential_gate(
    drift: Tensor,
    valid_patch_mask: Tensor,
    *,
    epsilon: float = 1.0e-6,
) -> Tensor:
    """Compute Eq. (7): ``exp(-d / max(median(d), epsilon))`` per image."""

    if drift.ndim != 2:
        raise ValueError("drift must have shape [B, N]")
    if valid_patch_mask.shape != drift.shape or valid_patch_mask.dtype != torch.bool:
        raise ValueError("valid_patch_mask must be boolean and match drift")
    if valid_patch_mask.device != drift.device:
        raise ValueError("valid_patch_mask and drift must share a device")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    drift = drift.float()
    if not torch.isfinite(drift).all() or bool((drift < 0.0).any()):
        raise ValueError("drift must contain finite, non-negative values")

    gate = torch.zeros_like(drift)
    for batch_index in range(drift.shape[0]):
        mask = valid_patch_mask[batch_index]
        values = drift[batch_index][mask]
        if values.numel() == 0:
            continue
        scale = values.median().clamp_min(epsilon)
        gate[batch_index][mask] = torch.exp(-values / scale)
    return gate


def expand_patch_coefficients(
    patch_coefficients: Tensor,
    valid_patch_mask: Tensor,
    *,
    n_storage_tokens: int,
) -> Tensor:
    """Apply Eq. (8) and prepend one shared coefficient for CLS/register tokens."""

    if patch_coefficients.ndim != 2:
        raise ValueError("patch_coefficients must have shape [B, N]")
    if valid_patch_mask.shape != patch_coefficients.shape or valid_patch_mask.dtype != torch.bool:
        raise ValueError("valid_patch_mask must be boolean and match patch_coefficients")
    if valid_patch_mask.device != patch_coefficients.device:
        raise ValueError("valid_patch_mask and patch_coefficients must share a device")
    if n_storage_tokens < 0:
        raise ValueError("n_storage_tokens must be non-negative")
    if not torch.isfinite(patch_coefficients).all():
        raise ValueError("patch_coefficients must be finite")

    counts = valid_patch_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    special = (patch_coefficients * valid_patch_mask).sum(dim=-1, keepdim=True)
    special = special / counts.to(patch_coefficients.dtype)
    special = special.expand(-1, n_storage_tokens + 1)
    patches = torch.where(
        valid_patch_mask, patch_coefficients, torch.zeros_like(patch_coefficients)
    )
    return torch.cat((special, patches), dim=1).unsqueeze(-1)


def gated_endpoint_update(current: Tensor, proposal: Tensor, coefficients: Tensor) -> Tensor:
    """Compute Eq. (9) without mutating the current state or proposal."""

    if current.ndim != 3 or current.shape != proposal.shape:
        raise ValueError("current and proposal must have the same [B, T, C] shape")
    if coefficients.shape != (current.shape[0], current.shape[1], 1):
        raise ValueError("coefficients must have shape [B, T, 1]")
    if not torch.isfinite(coefficients).all():
        raise ValueError("coefficients must be finite")
    coefficients = coefficients.to(dtype=current.dtype)
    return current + coefficients * (proposal - current)
