"""Separate image encodings for the shared-content probability-product experiment."""

from pathlib import Path

import torch
from torch.nn import functional as F

from tf_sbir.text_visual_fusion import TextQuery, check_file, CHECKPOINT_SHA


BANK_SHA = "c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e"
VISUAL_WEIGHT = .25


@torch.inference_mode()
def fixed_query(model, features):
    """Return the unchanged B1 vector and the eight probabilities used to create it."""
    chunks, probabilities = [], []
    for native in features.split(128):
        text, ids, _ = model.describe(native)
        x = F.normalize(native.double(), dim=1)
        x = F.normalize(x-(x@model.domain)@model.domain.T, dim=1)
        x = F.normalize(x-(x@model.common)@model.common.T, dim=1)
        x = F.normalize((x@model.input_basis)*model.input_scale, dim=1)
        values = (x@model.atoms.T).gather(1,ids)
        mass = (30*values).softmax(1)
        reconstructed = F.normalize((mass[:,:,None]*model.output_atoms[ids]).sum(1),dim=1)
        assert (reconstructed-text).abs().max() < 1e-6
        sparse = torch.zeros((len(native),len(model.atoms)),device=native.device)
        probabilities.append(sparse.scatter_(1,ids,mass.float()))
        chunks.append(text)
    return torch.cat(chunks),torch.cat(probabilities)


def maps(probability, kind):
    if kind == "root":
        return probability.sqrt()
    if kind == "linear":
        return F.normalize(probability,dim=1)
    raise ValueError(kind)


class Dictionaries:
    def __init__(self, assets, checkpoint):
        self.text = TextQuery(assets/"constants.pt")
        raw = assets/"raw-text-bank.pt"
        check_file(raw,BANK_SHA)
        bank = torch.load(raw, map_location="cuda",weights_only=True)
        self.photo_words = F.normalize(bank["target"].float(),dim=1)
        self.sketch_words = F.normalize(bank["source"].float(),dim=1)
        self.b1_words = F.normalize(self.text.output_atoms.float(),dim=1)
        check_file(checkpoint,CHECKPOINT_SHA)
        ck = torch.jit.load(str(checkpoint),map_location="cpu").eval()
        for parameter in ck.parameters():
            parameter.requires_grad_(False)
        self.scale = ck.logit_scale.float().exp().item()
        vis = ck.visual
        block = vis.transformer.resblocks._modules["11"]
        values = block.mlp.c_proj.weight.float().T
        centered = values-values.mean(1,keepdim=True)
        self.neurons = F.normalize((centered*vis.ln_post.weight.float())@vis.proj.float(),dim=1).cuda()

    def frames(self, name, q, g, p_query):
        bank,temperature,kind = name.split("_")
        tau = self.scale if temperature == "clip" else 30.
        if bank == "neuron":
            dict_q = self.neurons
            # These two probability tables depend only on visual weights and one image each.
            pq = (tau*(q["patch"]@dict_q.T)).softmax(1)
            pg = (tau*(g["patch"]@dict_q.T)).softmax(1)
        else:
            pq = p_query
            dictionary = self.photo_words if bank == "photo" else self.b1_words
            pg = (tau*(g["native"]@dictionary.T)).softmax(1)
        return maps(pq,kind),maps(pg,kind)


def score(text, visual, affinity, mode):
    """Every case is an inner product of independent, unit-length feature maps."""
    t = (1-VISUAL_WEIGHT)*text
    v = VISUAL_WEIGHT*visual
    if mode == "affinity":
        return affinity
    if mode == "text_product":
        return text*affinity
    if mode == "visual_product":
        return visual*affinity
    if mode == "both":
        return (t+v)*affinity
    if mode == "text":
        return t*affinity+v
    if mode == "visual":
        return t+v*affinity
    if mode == "shuffle":
        return (t+v)*affinity
    raise ValueError(mode)
