"""Replace a sketch's coordinates only on public noun contrasts realized in a fixed photo frame."""

import math

import torch
from torch.nn import functional as F

from tf_sbir.conditional_response import ResponseFrame


def helmert(k, device):
    matrix = torch.zeros(k - 1, k, device=device, dtype=torch.float64)
    for i in range(1, k):
        matrix[i - 1, :i] = 1 / math.sqrt(i * (i + 1))
        matrix[i - 1, i] = -i / math.sqrt(i * (i + 1))
    return matrix


class PhotoCoordinates:
    def __init__(self, native, patch, drawing, photo, photo_whitener):
        self.frame = ResponseFrame(native, patch, native)
        self.drawing = drawing
        scores = 100 * (native @ photo.T)
        centered = scores - scores.mean(0)
        self.words = (centered.T @ self.frame.frame / math.sqrt(len(native))).double()
        self.photo_mass = scores.softmax(1)
        self.native = F.normalize(native @ photo_whitener, dim=1)

    def targets(self, text, local_mass):
        signals = {"b1": text @ self.native.T, "word": local_mass @ self.photo_mass.T}
        result = {}
        for name, s in signals.items():
            response = F.normalize(s - s.mean(1, keepdim=True), dim=1)
            result[name] = response @ self.frame.frame
            result[name + "_wrong"] = response.roll(971, 1) @ self.frame.frame
        return result

    def axes(self, ids, displacements, masses):
        h = helmert(ids.shape[1], ids.device)
        e = h @ self.words[ids]
        val, vec = torch.linalg.eigh((e @ e.transpose(1, 2)).cpu())
        assert (val[:, 0] > 1e-9 * val[:, -1]).all()
        inv = ((vec * val.rsqrt()[:, None, :]) @ vec.transpose(1, 2)).to(ids.device)
        basis = inv @ e
        logits = 100 * (displacements @ self.drawing[ids].transpose(1, 2))
        logits = (logits - (masses[:, :, None] * logits).sum(1, keepdim=True)).double() @ h.T
        weights = masses / (1 - masses.square().sum(1, keepdim=True)).clamp_min(1e-8).sqrt()
        whitened = (logits @ inv) * weights[:, :, None]
        gram = whitened.transpose(1, 2) @ whitened
        eye = torch.eye(gram.shape[1], dtype=torch.float64)
        reliability = torch.linalg.inv(eye + gram.cpu()).to(ids.device)
        return basis, reliability

    def repair(self, visual, target, basis, reliability):
        old = visual.double()[:, None, :]
        t = target.double()[:, None, :]
        present = old @ basis.transpose(1, 2)
        desired = t @ basis.transpose(1, 2)
        missing = old - present @ basis
        exact = missing + desired @ basis
        assert (exact @ basis.transpose(1, 2) - desired).abs().max() < 1e-6
        rotated = missing + (F.normalize(desired, dim=2) * present.norm(dim=2, keepdim=True)) @ basis
        assert (rotated.norm(dim=2) - old.norm(dim=2)).abs().max() < 1e-5
        shrunk = old + ((desired - present) @ reliability) @ basis
        outputs = {"replace": exact, "rotate": rotated, "reliable": shrunk, "erase": missing}
        return {k: F.normalize(v[:, 0], dim=1).float() for k, v in outputs.items()}


def matched_angle(original, moved, reference):
    cosine = (original * moved).sum(1, keepdim=True).clamp(-1, 1)
    tangent = F.normalize(reference - (reference * original).sum(1, keepdim=True) * original, dim=1)
    return cosine * original + (1 - cosine.square()).clamp_min(0).sqrt() * tangent
