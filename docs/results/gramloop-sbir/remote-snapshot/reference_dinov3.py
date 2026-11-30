"""Minimal DINOv3 token routing for the paper's GramLoop forward."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import PAPER_CONFIG, GramLoopConfig
from .core import (
    expand_patch_coefficients,
    gated_endpoint_update,
    global_cosine_gram_mse_drift,
    median_exponential_gate,
    resolve_valid_patch_mask,
)


@dataclass(frozen=True, slots=True)
class ReplayDiagnostics:
    """Float32 patch statistics for one additional replay."""

    step: int
    drift: Tensor
    gate: Tensor
    coefficient: Tensor


@dataclass(frozen=True, slots=True)
class GramLoopResult:
    """Raw, candidate-consistent DINOv3 states produced by GramLoop."""

    intermediate_layers: tuple[Tensor, ...]
    final_state: Tensor
    endpoint_state: Tensor
    spatial_shape: tuple[int, int]
    requested_layers: tuple[int, ...]
    diagnostics: tuple[ReplayDiagnostics, ...]


def _requested_layers(n: int | Sequence[int], depth: int) -> tuple[int, ...]:
    if isinstance(n, int):
        if not 1 <= n <= depth:
            raise ValueError(f"n must be in [1, {depth}]")
        requested = tuple(range(depth - n, depth))
    else:
        requested = tuple(int(index) for index in n)
        if not requested:
            raise ValueError("n must request at least one layer")
    if len(set(requested)) != len(requested):
        raise ValueError("requested layer indices must be unique")
    invalid = [index for index in requested if not 0 <= index < depth]
    if invalid:
        raise ValueError(f"requested layer indices outside [0, {depth - 1}]: {invalid}")
    return requested


def _rope_embeddings(backbone: nn.Module, spatial_shape: tuple[int, int]) -> Any:
    getter = getattr(backbone, "_get_rope_embeddings", None)
    if getter is not None:
        rope = getter(spatial_shape)
        if isinstance(rope, list):
            raise TypeError("GramLoop supports one shared image shape per batch")
        return rope
    rope_embed = getattr(backbone, "rope_embed", None)
    if rope_embed is None:
        return None
    height, width = spatial_shape
    return rope_embed(H=height, W=width)


def _final_norm_fp32(backbone: nn.Module, state: Tensor) -> Tensor:
    norm = backbone.norm
    if not isinstance(norm, nn.LayerNorm):
        raise TypeError(
            f"GramLoop final-layer guidance requires nn.LayerNorm, got {type(norm).__name__}"
        )
    weight = None if norm.weight is None else norm.weight.float()
    bias = None if norm.bias is None else norm.bias.float()
    with torch.autocast(device_type=state.device.type, enabled=False):
        return F.layer_norm(state.float(), norm.normalized_shape, weight, bias, norm.eps)


def run_gramloop(
    backbone: nn.Module,
    images: Tensor,
    *,
    n: int | Sequence[int] = 1,
    config: GramLoopConfig = PAPER_CONFIG,
    valid_patch_mask: Tensor | None = None,
    masks: Tensor | None = None,
) -> GramLoopResult:
    """Run the sole GramLoop trajectory retained by this repository.

    The function uses the standard DINOv3 token preparation, block list, RoPE,
    and final LayerNorm. It does not change parameters, task adapters, or heads.
    Requested taps inside ``[loop_start, loop_end)`` are rejected because no
    candidate-consistent state exists there after an endpoint update.
    """

    if not isinstance(images, Tensor) or images.ndim != 4:
        raise TypeError("images must be a [B, C, H, W] tensor")
    if bool(getattr(backbone, "chunked_blocks", False)):
        raise ValueError("chunked DINOv3 block containers are not supported")
    blocks = backbone.blocks
    depth = len(blocks)
    config.validate(depth)
    requested = _requested_layers(n, depth)
    ambiguous = [index for index in requested if config.loop_start <= index < config.loop_end]
    if ambiguous:
        raise ValueError(
            "requested taps inside a multi-block replay window are ambiguous; "
            f"got {ambiguous}, window [{config.loop_start}, {config.loop_end}]"
        )

    token_state, spatial_shape = backbone.prepare_tokens_with_masks(images, masks)
    if not isinstance(token_state, Tensor):
        raise TypeError("DINOv3 token preparation must return one tensor")
    height, width = spatial_shape
    patch_count = height * width
    special_count = int(backbone.n_storage_tokens) + 1
    if token_state.shape[1] != special_count + patch_count:
        raise ValueError("DINOv3 token count does not match the image patch grid")
    valid = resolve_valid_patch_mask(
        valid_patch_mask,
        batch_size=token_state.shape[0],
        patch_count=patch_count,
        device=token_state.device,
    )
    rope = _rope_embeddings(backbone, spatial_shape)
    requested_set = set(requested)
    outputs: dict[int, Tensor] = {}

    def apply_range(state: Tensor, start: int, stop: int, *, capture: bool) -> Tensor:
        for block_index in range(start, stop):
            state = blocks[block_index](state, rope)
            if capture and block_index in requested_set:
                outputs[block_index] = state
        return state

    token_state = apply_range(token_state, 0, config.loop_start, capture=True)
    anchor_endpoint = apply_range(
        token_state, config.loop_start, config.loop_end + 1, capture=False
    )
    if not torch.isfinite(anchor_endpoint).all():
        raise FloatingPointError("GramLoop anchor endpoint contains NaN or Inf")

    def run_suffix(endpoint: Tensor, *, capture: bool) -> Tensor:
        if capture and config.loop_end in requested_set:
            outputs[config.loop_end] = endpoint
        return apply_range(endpoint, config.loop_end + 1, depth, capture=capture)

    anchor_final = run_suffix(anchor_endpoint, capture=False)
    anchor_patches = _final_norm_fp32(backbone, anchor_final)[:, special_count:]
    current_endpoint = anchor_endpoint
    diagnostics: list[ReplayDiagnostics] = []

    for step in range(1, config.replays + 1):
        proposal_endpoint = apply_range(
            current_endpoint, config.loop_start, config.loop_end + 1, capture=False
        )
        if not torch.isfinite(proposal_endpoint).all():
            raise FloatingPointError(f"GramLoop replay {step} proposal contains NaN or Inf")
        proposal_final = run_suffix(proposal_endpoint, capture=False)
        proposal_patches = _final_norm_fp32(backbone, proposal_final)[:, special_count:]
        drift, _ = global_cosine_gram_mse_drift(
            proposal_patches,
            anchor_patches,
            valid_patch_mask=valid,
            epsilon=config.epsilon,
        )
        gate = median_exponential_gate(drift, valid, epsilon=config.epsilon)
        # Match the original implementation's FP32 multiplication-before-cast order.
        patch_coefficient = config.alpha * gate
        full_coefficient = expand_patch_coefficients(
            patch_coefficient,
            valid,
            n_storage_tokens=int(backbone.n_storage_tokens),
        )
        current_endpoint = gated_endpoint_update(
            current_endpoint, proposal_endpoint, full_coefficient
        )
        if not torch.isfinite(current_endpoint).all():
            raise FloatingPointError(f"GramLoop replay {step} endpoint contains NaN or Inf")
        diagnostics.append(
            ReplayDiagnostics(
                step=step,
                drift=drift,
                gate=gate,
                coefficient=patch_coefficient,
            )
        )

    final_state = run_suffix(current_endpoint, capture=True)
    if not torch.isfinite(final_state).all():
        raise FloatingPointError("GramLoop final state contains NaN or Inf")
    missing = [index for index in requested if index not in outputs]
    if missing:
        raise RuntimeError(f"failed to collect requested layers: {missing}")
    return GramLoopResult(
        intermediate_layers=tuple(outputs[index] for index in requested),
        final_state=final_state,
        endpoint_state=current_endpoint,
        spatial_shape=spatial_shape,
        requested_layers=requested,
        diagnostics=tuple(diagnostics),
    )


def _normalize_outputs(backbone: nn.Module, outputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    special_count = int(backbone.n_storage_tokens) + 1
    if bool(getattr(backbone, "untie_cls_and_patch_norms", False)):
        cls_norm = backbone.cls_norm
        return tuple(
            torch.cat(
                (cls_norm(output[:, :special_count]), backbone.norm(output[:, special_count:])),
                dim=1,
            )
            for output in outputs
        )
    return tuple(backbone.norm(output) for output in outputs)


def get_intermediate_layers(
    backbone: nn.Module,
    images: Tensor,
    *,
    n: int | Sequence[int] = 1,
    config: GramLoopConfig = PAPER_CONFIG,
    reshape: bool = False,
    return_class_token: bool = False,
    return_extra_tokens: bool = False,
    norm: bool = True,
    valid_patch_mask: Tensor | None = None,
    masks: Tensor | None = None,
) -> tuple:
    """DINOv3-compatible intermediate-layer interface backed by GramLoop."""

    result = run_gramloop(
        backbone,
        images,
        n=n,
        config=config,
        valid_patch_mask=valid_patch_mask,
        masks=masks,
    )
    outputs = result.intermediate_layers
    if norm:
        outputs = _normalize_outputs(backbone, outputs)
    special_count = int(backbone.n_storage_tokens) + 1
    class_tokens = tuple(output[:, 0] for output in outputs)
    extra_tokens = tuple(output[:, 1:special_count] for output in outputs)
    patch_tokens = tuple(output[:, special_count:] for output in outputs)
    if reshape:
        batch_size = images.shape[0]
        height, width = result.spatial_shape
        patch_tokens = tuple(
            output.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
            for output in patch_tokens
        )
    if not return_class_token and not return_extra_tokens:
        return patch_tokens
    if return_class_token and not return_extra_tokens:
        return tuple(zip(patch_tokens, class_tokens, strict=True))
    if not return_class_token and return_extra_tokens:
        return tuple(zip(patch_tokens, extra_tokens, strict=True))
    return tuple(zip(patch_tokens, class_tokens, extra_tokens, strict=True))


class GramLoopBackbone(nn.Module):
    """Proxy that gives existing dense heads a GramLoop intermediate-layer API."""

    def __init__(
        self,
        backbone: nn.Module,
        config: GramLoopConfig = PAPER_CONFIG,
        *,
        autocast_dtype: torch.dtype | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        config.validate(len(backbone.blocks))
        if autocast_dtype not in {None, torch.float32, torch.bfloat16}:
            raise ValueError("autocast_dtype must be None, float32, or bfloat16")
        if output_dtype not in {None, torch.float32, torch.bfloat16}:
            raise ValueError("output_dtype must be None, float32, or bfloat16")
        self.backbone = backbone
        self.config = config
        self.autocast_dtype = autocast_dtype
        self.output_dtype = output_dtype
        self.train(backbone.training)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            backbone = super().__getattr__("backbone")
            return getattr(backbone, name)

    def get_intermediate_layers(self, images: Tensor, **kwargs: Any) -> tuple:
        use_autocast = self.autocast_dtype not in {None, torch.float32}
        if use_autocast and images.device.type not in {"cpu", "cuda"}:
            raise ValueError(
                f"autocast dtype {self.autocast_dtype} is unsupported on {images.device.type}"
            )
        context = (
            torch.autocast(device_type=images.device.type, dtype=self.autocast_dtype)
            if use_autocast
            else nullcontext()
        )
        with context:
            outputs = get_intermediate_layers(self.backbone, images, config=self.config, **kwargs)
        if self.output_dtype is None:
            return outputs

        def cast(value: Any) -> Any:
            if isinstance(value, Tensor):
                return value.to(dtype=self.output_dtype)
            if isinstance(value, tuple):
                return tuple(cast(item) for item in value)
            if isinstance(value, list):
                return [cast(item) for item in value]
            return value

        return cast(outputs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # GramLoop is defined for dense intermediate features. Preserve the
        # upstream classification forward for callers that happen to use it.
        return self.backbone(*args, **kwargs)
