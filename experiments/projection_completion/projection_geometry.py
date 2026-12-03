"""Exact visual row/kernel decomposition, separate from the baseline geometry module."""
import torch
from torch.nn.functional import normalize


class Completion:
    @torch.inference_mode()
    def __init__(self, projector):
        self.p = projector.double()
        u, s, vh = torch.linalg.svd(self.p, full_matrices=True)
        tol = float(s[0]) * max(self.p.shape) * torch.finfo(torch.float64).eps
        assert self.p.shape == (768, 512) and int((s > tol).sum()) == 512
        self.inverse = (vh.T / s) @ u[:, :512].T
        self.null = u[:, 512:]
        self.singular = s
        self.construction = dict(
            rank=512, null_dimension=256, singular_min=float(s[-1]), singular_max=float(s[0]),
            condition=float(s[0] / s[-1]), rank_tolerance=tol,
            inverse_error=float((self.inverse @ self.p - torch.eye(512, device='cuda', dtype=torch.float64)).abs().max()),
            null_error=float((self.null.T @ self.p).abs().max()),
            complement_error=float((self.p @ self.inverse + self.null @ self.null.T - torch.eye(768, device='cuda', dtype=torch.float64)).abs().max()))
        assert max(self.construction[k] for k in ['inverse_error', 'null_error', 'complement_error']) < 1e-11

    @torch.inference_mode()
    def __call__(self, hidden, text):
        h, z = hidden.double(), normalize(text.double(), dim=-1)
        original = h @ self.p
        target = original.norm(dim=-1, keepdim=True) * z
        row = target @ self.inverse
        coordinates = h @ self.null
        null = coordinates @ self.null.T
        completed = row + null
        rotated = row + coordinates.roll(1, dims=-1) @ self.null.T
        direct = h + (target - original) @ self.inverse
        errors = dict(
            direct_formula=float((completed - direct).abs().max()),
            projection=float((completed @ self.p - target).abs().max()),
            rotated_projection=float((rotated @ self.p - target).abs().max()),
            rotation_norm=float((completed.norm(dim=-1) - rotated.norm(dim=-1)).abs().max()),
            null_preservation=float(((completed - h) @ self.null).abs().max()))
        assert max(errors.values()) < 1e-10, errors
        outputs = dict(native_hidden768=h, text_row_only=row, text_preserve_null=completed,
                       text_rotated_null=rotated, null_only=null)
        statistics = dict(null_energy_fraction=null.square().sum(-1) / h.square().sum(-1),
                          completion_norm_ratio=completed.norm(dim=-1) / h.norm(dim=-1),
                          row_lift_norm=row.norm(dim=-1), original_projected_norm=original.norm(dim=-1),
                          null_norm=null.norm(dim=-1))
        return {k: normalize(v, dim=-1).float() for k, v in outputs.items()}, statistics, errors

    @torch.inference_mode()
    def gallery(self, hidden):
        h = hidden.double()
        return dict(full=normalize(h, dim=-1).float(),
                    null=normalize((h @ self.null) @ self.null.T, dim=-1).float())
