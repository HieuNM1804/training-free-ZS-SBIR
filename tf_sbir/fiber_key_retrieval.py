"""Read the last MLP's input keys by matching its output directions to one image."""

import torch
from torch.nn import functional as F

from tf_sbir.layernorm_fiber import Fiber, orbit, reject


class ReverseMemory(Fiber):
    def __init__(self, reader):
        super().__init__(reader)
        values = self.layer.mlp.c_proj.weight.T
        centered = values - values.mean(dim=1, keepdim=True)
        self.values = F.normalize((centered * self.visual.ln_post.weight) @ self.visual.proj)
        keys = self.layer.mlp.c_fc.weight * self.layer.ln_2.weight
        self.keys = F.normalize(keys - keys.mean(dim=1, keepdim=True))

    def address(self, direction):
        # One distribution over the frozen CLIP MLP units. Scale is CLIP's own logit scale.
        weights = (100 * (F.normalize(direction) @ self.values.T)).softmax(1)
        return weights @ self.keys, weights @ self.keys.roll(971, 0)

    def rotate(self, hidden, fixed, donor, length):
        # Match the carrier intervention's chord length inside the exact sphere.
        normal = F.normalize(fixed @ self.basis)
        initial = reject(hidden @ self.basis, normal)
        unit = F.normalize(initial)
        tangent = reject(reject(donor @ self.basis, normal), unit)
        radius = initial.norm(dim=1, keepdim=True)
        ratio = (length / radius.clamp_min(1e-8)).clamp(0, 2)
        cosine = 1 - ratio.square() / 2
        sine = ratio * (1 - ratio.square() / 4).clamp_min(0).sqrt()
        delta = (cosine - 1) * initial + sine * radius * F.normalize(tangent)
        valid = (tangent.norm(dim=1, keepdim=True) > 1e-8) & (radius > 1e-8)
        return torch.where(valid, delta, 0.) @ self.basis.T

    def directions(self, carrier, message, text):
        h = carrier + message
        frozen = self.mlp(h)
        own = orbit(h, carrier, frozen, self.basis)["toward"]
        length = own.norm(dim=1, keepdim=True)
        yield "carrier", own
        sources = {"image": self.readout(h + frozen), "patch": message @ self.visual.proj, "noun": text}
        for name, address in sources.items():
            target, wrong = self.address(address)
            yield name, self.rotate(h, frozen, target, length)
            yield name + "_wrong", self.rotate(h, frozen, wrong, length)
