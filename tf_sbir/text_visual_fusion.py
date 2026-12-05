"""Inductive sketch-to-photo retrieval using the frozen text query and visual evidence."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.cls_patch_selectivity import reject_reference


CHECKPOINT_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CONSTANTS_SHA = "99a2b9a85fa78dc4892fcfcb4a13dc312b89f073e52a3afaeeb81469d8fcb7e1"
FULL_MODEL_SHA = "0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0"
VIEWS = {
    "native": ("native", "native"),
    "patch": ("patch", "patch"),
    "delivery": ("delivery", "delivery"),
    "patch_to_rgb": ("patch", "native"),
    "delivery_to_rgb": ("delivery", "native"),
}


def check_file(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected asset checksum for {path}")


class VisualReadouts:
    """Three descriptors from the same RGB input and the same first eleven blocks."""

    def __init__(self, checkpoint, device="cuda"):
        check_file(checkpoint, CHECKPOINT_SHA)
        jit = torch.jit.load(str(checkpoint), map_location="cpu")
        model = build_model(jit.state_dict()).float().eval().requires_grad_(False)
        digest = hashlib.sha256()
        for p in model.parameters():
            digest.update(p.detach().numpy().tobytes())
        if digest.hexdigest() != FULL_MODEL_SHA:
            raise ValueError("Pretrained parameters differ from Baseline 1.")
        self.visual = model.visual.to(device)
        self.blocks = list(self.visual.transformer.resblocks.children())

    @torch.inference_mode()
    def __call__(self, pixels):
        v = self.visual
        grid = v.conv1(pixels.to(v.proj)).flatten(2).transpose(1, 2)
        cls = v.class_embedding.expand(len(grid), 1, -1)
        z = v.ln_pre(torch.cat((cls, grid), dim=1) + v.positional_embedding).transpose(0, 1)
        for block in self.blocks[:-1]:
            z = block(z)
        last = self.blocks[-1]
        native = F.normalize(v.ln_post(last(z)[0]) @ v.proj, dim=-1)
        x = last.ln_1(z).transpose(0, 1)
        attn = last.attn
        wq, wk, wv = attn.in_proj_weight.chunk(3)
        bq, bk, bv = attn.in_proj_bias.chunk(3)
        q = F.linear(x[:, 0], wq, bq).reshape(-1, 12, 64)
        k = F.linear(x, wk, bk).reshape(-1, 50, 12, 64).transpose(1, 2)
        weights = ((q.unsqueeze(2) @ k.transpose(2, 3)) / 8).softmax(-1)
        self_v = F.linear(x[:, 0], wv, bv).reshape(-1, 12, 64)
        self_message = (weights[:, :, 0, :1] * self_v).reshape(-1, 768)
        muted = z[0] + F.linear(self_message, attn.out_proj.weight, attn.out_proj.bias)
        reference = v.ln_post(muted + last.mlp(last.ln_2(muted))) @ v.proj

        # TraceCLIP equations 1–2, summed over patches before a linear projection.
        # The value and output matrices in that contribution exclude their biases.
        vals = F.linear(x[:, 1:], wv).reshape(-1, 49, 12, 64).transpose(1, 2)
        message = (weights[..., 1:] @ vals).reshape(-1, 768)
        patch = F.normalize(F.linear(message, attn.out_proj.weight) @ v.proj, dim=-1)
        return {"native": native, "patch": patch, "delivery": reject_reference(native, reference)}


class TextQuery:
    """Baseline 1 with its original top-8 weights and public text geometry."""

    def __init__(self, constants, device="cuda"):
        check_file(constants, CONSTANTS_SHA)
        state = torch.load(constants, map_location=device, weights_only=True)
        for name in ("domain", "common", "input_basis", "input_scale", "atoms", "target",
                     "output_basis", "output_scale"):
            setattr(self, name, state[name].double())
        self.output_atoms = self.to_output(self.target)

    def to_output(self, raw):
        return ((raw @ self.output_basis) * self.output_scale) @ self.output_basis.T

    @torch.inference_mode()
    def describe(self, sketches):
        z = F.normalize(sketches.double(), dim=-1)
        z = F.normalize(z - (z @ self.domain) @ self.domain.T, dim=-1)
        z = F.normalize(z - (z @ self.common) @ self.common.T, dim=-1)
        z = F.normalize((z @ self.input_basis) * self.input_scale, dim=-1)
        values, ids = (z @ self.atoms.T).topk(8, dim=-1)
        weights = (30 * values).softmax(-1)
        raw = (self.target[ids] * weights[:, :, None]).sum(1)
        combined = self.to_output(raw)
        text = F.normalize(F.normalize(combined, dim=-1), dim=-1).float()
        lengths = self.output_atoms[ids].norm(dim=-1)
        agreement = (combined.norm(dim=-1) / (weights * lengths).sum(-1)).square().clamp(0, 1)
        return text, ids, (1 - agreement).float()

    @torch.inference_mode()
    def noun_basis(self, ids):
        # Each 8 by 8 Gram matrix uses just one sketch's selected text atoms.
        atoms = F.normalize(self.output_atoms[ids], dim=-1)
        gram = atoms @ atoms.transpose(1, 2)
        values, vectors = torch.linalg.eigh(gram)
        tol = 512 * torch.finfo(gram.dtype).eps * values[:, -1:]
        inverse = torch.where(values > tol, values.clamp_min(1e-30).rsqrt(), 0)
        return ((vectors * inverse[:, None, :]).transpose(1, 2) @ atoms).float()


def visual_remainder(visual, basis):
    coefficients = visual.unsqueeze(1) @ basis.transpose(1, 2)
    residual = visual - (coefficients @ basis).squeeze(1)
    return torch.where(residual.norm(dim=-1, keepdim=True) > 1e-6, F.normalize(residual, dim=-1), visual)


def fused_query(text, visual, visual_weight):
    """Encode a query for cosine search in a gallery built by fused_gallery."""
    w = torch.as_tensor(visual_weight, dtype=visual.dtype, device=visual.device).reshape(-1, 1)
    return F.normalize(torch.cat(((1-w) * text, w * visual), dim=-1), dim=-1)


def fused_gallery(native, visual):
    return F.normalize(torch.cat((native, visual), dim=-1), dim=-1)
