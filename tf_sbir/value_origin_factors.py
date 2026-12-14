"""Exact three-way dissection of the first L2 normalization on a seen reference bank."""

from itertools import product

import torch
from torch.nn import functional as F

from tf_sbir.single_noun import geometry


CONDITIONS = tuple("".join(bits) for bits in product("01", repeat=3))


def split_reference(raw, offset):
    """Mean and whitener for raw values and for values normalized about three origins."""
    mu, white, _ = geometry(raw)
    states = {}
    for name, v in (("native", torch.zeros_like(offset)), ("folded", -offset), ("mirror", offset)):
        y = raw+v
        unit = F.normalize(y, dim=1)
        avg, whitener, _ = geometry(unit)
        length = y.norm(dim=1, keepdim=True)
        center = length.mean(0, keepdim=True)
        covariance = (length-center).T @ (unit-avg)/len(raw)
        assert torch.allclose(covariance, mu+v-center*avg, atol=1e-5, rtol=1e-5)
        states[name] = (v, avg, center, mu+v-center*avg, whitener)
    return mu, white, states


def factor(raw, model):
    mu, white, states = model
    residual = raw-mu
    common = F.normalize(residual @ white, dim=1)
    features = {"shared": common}
    diagnostic, err = [], []
    for name, (v, avg, center, constant, whitener) in states.items():
        length = (raw+v).norm(dim=1, keepdim=True)
        radial = (center-length)*avg
        for bits in CONDITIONS[1:]:
            z = residual
            if bits[0] == "1":
                z = z+constant
            if bits[1] == "1":
                z = z+radial
            w = whitener if bits[2] == "1" else white
            features[name+bits] = F.normalize(z @ w, dim=1)
        direct = F.normalize((F.normalize(raw+v, dim=1)-avg) @ whitener, dim=1)
        err.append((features[name+"111"]-direct).abs().max())
        diagnostic.append(torch.cat((length/center, constant.norm().expand(len(raw), 1),
                                     radial.norm(dim=1, keepdim=True), residual.norm(dim=1, keepdim=True)), 1))
    return features, torch.stack(diagnostic, 1), torch.stack(err)
