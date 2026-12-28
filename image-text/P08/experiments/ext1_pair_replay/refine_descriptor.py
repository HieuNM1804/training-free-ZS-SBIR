"""Single-image readout for frozen OpenAI CLIP ViT-B/32. No labels or gallery inputs.

Use from_clip_text with the frozen FP32 text encoder, then call descriptor on
each batch of unit-length projected CLIP image features. Rank by sketch @ photo.T.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "fixed_prefix_routing" / "tokens.json"
NATIVE = HERE / "native_ids.npy"


def support():
    """Return public prompts, all native round-trip tokens and the new-word mask."""
    if sha256(PUBLIC.read_bytes()).hexdigest() != "9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4":
        raise ValueError("Unexpected CLIP prompt bank")
    if sha256(NATIVE.read_bytes()).hexdigest() != "d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66":
        raise ValueError("Unexpected CLIP token IDs")
    prompts = json.loads(PUBLIC.read_bytes())["ids"]
    native = np.load(NATIVE)
    old = {row[5] for row in prompts[0] if len(row) == 8}
    extra = torch.tensor([int(w) not in old for w in native])
    assert len(old) == 355 and int(extra.sum()) == 32520
    return prompts, torch.from_numpy(native).long(), extra


def normalized_evidence(logits, mass):
    """One feature with a common numerical scale, no further normalization."""
    posterior = (logits + mass.log()).softmax(dim=-1)
    return posterior * (mass.min() / mass).sqrt()


class ReferenceMeasure:
    @torch.inference_mode()
    def __init__(self, public, native):
        _, _, extra = support()
        if public.shape != (2, 601, 512) or native.shape != (2, len(extra), 512):
            raise ValueError("Expected two aligned CLIP text banks in sketch, photo order")
        if public.device != native.device or public.dtype != torch.float or native.dtype != torch.float:
            raise ValueError("Text features must be float32 on a common device")
        self.text = torch.cat((public, native[:, extra.to(native.device)]), dim=1)
        self.mass = self.text.new_ones(self.text.shape[1])
        n = public.shape[1]
        self.mass[:n] /= 2 * n
        self.mass[n:] /= 2 * (len(self.mass) - n)

    @classmethod
    @torch.inference_mode()
    def from_clip_text(cls, clip):
        """Build once per checkpoint. No sketch or gallery examples required."""
        if clip.training:
            raise ValueError("Use eval mode for frozen CLIP")
        prompts, ids, _ = support()
        device = next(clip.parameters()).device
        public = torch.zeros(2, 601, 77, dtype=torch.long)
        native = torch.zeros(2, len(ids), 77, dtype=torch.long)
        for role, rows in enumerate(prompts):
            for i, row in enumerate(rows):
                public[role, i, :len(row)] = torch.tensor(row)
            native[role, :, :5] = torch.tensor(rows[0][:5])
            native[role, :, 5] = ids
            native[role, :, 6:8] = torch.tensor([269, 49407])

        def encode(table):
            parts = [clip.encode_text(b.to(device)).float() for b in table.flatten(0, 1).split(128)]
            return normalize(torch.cat(parts), dim=-1).view(2, -1, 512)
        return cls(encode(public), encode(native))

    @torch.inference_mode()
    def descriptor(self, unit_images, role):
        """Accept a single [512] vector or a batch [n,512]. No cross-row statistics."""
        if role not in ("sketch", "photo"):
            raise ValueError("Role must be sketch or photo")
        if unit_images.ndim not in (1, 2) or unit_images.shape[-1] != 512:
            raise ValueError("Expected CLIP features with final dimension 512")
        if unit_images.dtype != torch.float or unit_images.device != self.text.device:
            raise ValueError("Expected float32 features on the text device")
        text = self.text[0 if role == "sketch" else 1]
        logits = 100 * (unit_images @ text.T)
        return normalized_evidence(logits, self.mass)
