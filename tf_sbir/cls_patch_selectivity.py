"""Read the contribution of final-block patch routing from a frozen CLIP ViT-B/32."""

import math

import torch
from torch.nn import functional as F


@torch.inference_mode()
def reject_reference(native, reference):
    """Return the unit component of native orthogonal to this image's reference."""
    native = F.normalize(native.float(), dim=-1)
    reference = F.normalize(reference.float(), dim=-1)
    residual = native - (native * reference).sum(-1, keepdim=True) * reference
    # The trunk produces half-precision outputs. Use the native direction when
    # the angle cannot be resolved at that precision, including the collinear case.
    resolved = residual.norm(dim=-1, keepdim=True) > torch.finfo(torch.float16).eps
    return torch.where(resolved, F.normalize(residual, dim=-1), native)


@torch.inference_mode()
def matched_angle(native, reference, target):
    """Move away from a control reference by the native-to-target angle."""
    control = reject_reference(native, reference)
    tangent = control - (control * native).sum(-1, keepdim=True) * native
    # If the control and native directions coincide, choose a reproducible
    # perpendicular direction using the axis least aligned with this image.
    axis = F.one_hot(native.abs().argmin(-1), native.shape[-1]).to(native)
    fallback = axis - (axis * native).sum(-1, keepdim=True) * native
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) > 1e-6, tangent, fallback)
    cosine = (native * target).sum(-1, keepdim=True).clamp(-1, 1)
    sine = (target - cosine * native).norm(dim=-1, keepdim=True)
    return F.normalize(cosine * native + sine * F.normalize(tangent, dim=-1), dim=-1)


class FinalPatchReadout:
    def __init__(self, visual):
        self.visual = visual.eval()
        for parameter in visual.parameters():
            parameter.requires_grad_(False)
        self.blocks = list(visual.transformer.resblocks.children())
        if (len(self.blocks) != 12 or tuple(visual.conv1.weight.shape) != (768, 3, 32, 32)
                or tuple(visual.positional_embedding.shape) != (50, 768)
                or tuple(visual.proj.shape) != (768, 512)):
            raise ValueError("Expected the OpenAI ViT-B/32 visual tower at 224 pixels.")
        cycle = torch.randperm(49, generator=torch.Generator().manual_seed(42))
        permutation = torch.empty_like(cycle)
        permutation[cycle] = cycle.roll(1)
        self.permutation = permutation.to(visual.proj.device)

    def _read_cls(self, cls, head_values):
        block = self.blocks[-1]
        flat = head_values.reshape(len(cls), 768).to(cls.dtype)
        update = F.linear(flat, block.attn.out_proj.weight, block.attn.out_proj.bias)
        residual = cls + update
        output = residual + block.mlp(block.ln_2(residual))
        return F.normalize((self.visual.ln_post(output) @ self.visual.proj).float(), dim=-1)

    @torch.inference_mode()
    def __call__(self, pixels, verify=False):
        v = self.visual
        grid = v.conv1(pixels).flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(grid.dtype).expand(len(grid), 1, -1)
        tokens = torch.cat((cls, grid), dim=1) + v.positional_embedding.to(grid.dtype)
        tokens = v.ln_pre(tokens).transpose(0, 1)
        for block in self.blocks[:-1]:
            tokens = block(tokens)

        last = self.blocks[-1]
        features = last.ln_1(tokens).transpose(0, 1)
        q, k, val = F.linear(features, last.attn.in_proj_weight, last.attn.in_proj_bias).chunk(3, dim=-1)

        def heads(x):
            return x.reshape(len(grid), -1, 12, 64).transpose(1, 2).float()

        weights = (heads(q[:, :1]) @ heads(k).transpose(-1, -2) / math.sqrt(64)).softmax(-1).squeeze(2)
        values = heads(val)
        self_value = weights[:, :, :1] * values[:, :, 0]
        patch_weights = weights[:, :, 1:]
        mass = patch_weights.sum(-1, keepdim=True)
        patch_values = values[:, :, 1:]
        uniform_value = mass * patch_values.mean(2)
        weighted_value = (patch_weights.unsqueeze(2) @ patch_values).squeeze(2)
        shuffled_value = (patch_weights[:, :, self.permutation].unsqueeze(2) @ patch_values).squeeze(2)
        native = self._read_cls(tokens[0], self_value + weighted_value)
        uniform = self._read_cls(tokens[0], self_value + uniform_value)
        conditional = patch_weights / mass.clamp_min(1e-30)
        result = {
            "native": native,
            "uniform": uniform,
            "no_patch": self._read_cls(tokens[0], self_value),
            "permuted": self._read_cls(tokens[0], self_value + shuffled_value),
            "patch_mass": mass.squeeze(2),
            "patch_entropy": -(conditional * conditional.clamp_min(1e-30).log()).sum(-1) / math.log(49),
        }
        if verify:
            original = F.normalize(v(pixels).float(), dim=-1)
            centered = ((patch_weights - mass / 49).unsqueeze(2) @ patch_values).squeeze(2)
            checks = {
                "min_native_cosine": (original * native).sum(-1).min().item(),
                "max_native_abs_error": (original - native).abs().max().item(),
                "max_covariance_identity_error": (centered - (weighted_value - uniform_value)).abs().max().item(),
            }
            if checks["min_native_cosine"] < 0.9999 or checks["max_covariance_identity_error"] > 1e-4:
                raise RuntimeError(f"Visual forward verification failed: {checks}")
            return result, checks
        return result
