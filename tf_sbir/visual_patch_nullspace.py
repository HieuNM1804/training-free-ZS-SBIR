"""Intervene on patch messages with a fixed raw visual projection."""

import torch
from torch.nn import functional as F


def subspaces(projection):
    matrix = projection.detach().double().cpu()
    frame, upper = torch.linalg.qr(matrix, mode="complete")
    rank = projection.shape[1]
    assert upper[:rank].diagonal().abs().min() > 1e-7
    visible, null = frame[:, :rank], frame[:, rank:]
    assert (null.T @ matrix).abs().max() < 1e-10
    return visible.to(projection), null.to(projection)


def coordinates(x, frame):
    return (x @ frame) @ frame.T


def change(original, donor, null, mode):
    delta = donor - original
    hidden = coordinates(delta, null)
    if mode == "null":
        return hidden
    if mode == "visible":
        return delta - hidden
    if mode == "whole":
        return delta
    if mode == "wrong":
        arbitrary = coordinates(delta, null.roll(137, 0))
        return F.normalize(arbitrary) * hidden.norm(dim=1, keepdim=True)
    if mode == "opposite":
        return -hidden
    raise ValueError(mode)


def output(reader, carrier, message, delta, route):
    old = carrier + message
    end = old + delta
    layer = reader.blocks[-1]
    skip = end if route in ("joint", "skip") else old
    gate = end if route in ("joint", "mlp") else old
    if route not in ("joint", "skip", "mlp"):
        raise ValueError(route)
    return F.normalize(reader.visual.ln_post(skip + layer.mlp(layer.ln_2(gate))) @ reader.visual.proj)
