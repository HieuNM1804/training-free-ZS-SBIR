"""Shared original embeddings, frozen classifier, anchor bank and canonical benchmark controls."""

from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import gaussian
from experiments.lexical_rank_calibration import block_interchange as block, common as data
from experiments.patch_context_transport import study as context
from tf_sbir import visual_patch_nullspace as model
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import TextQuery, VisualReadouts


def sources(*extra):
    return {**gaussian.sources(), **block.sources(), **data.sources(Path(__file__), Path(model.__file__), *extra)}


def prepare(split, phase, density=True):
    q, g, qp, ql, gl, paths, cls, coverage, idx, meta, err, through = data.prepare(split, phase)
    text = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    x = F.normalize(q["u"].double())
    for axis in (text.domain, text.common):
        x = F.normalize(x-(x@axis)@axis.T)
    logits = F.normalize((x @ text.input_basis) * text.input_scale) @ text.atoms.T
    vals, ids = logits.topk(601, dim=1)
    weights = torch.zeros_like(logits).scatter_(1, ids, (30 * vals).softmax(1)).float()
    memory = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
    _, _, dual = geometry(memory["native"])
    atoms = text.output_atoms.float() @ dual
    q["t"] = F.normalize(weights @ atoms)
    q["lex"] = F.normalize((qp * q["b1_p"]).sqrt(), p=1, dim=1)
    g["lex"] = g["p"]
    qpaths = [paths["sketch"][j] for j in idx]
    q["c"], q["m"] = context.collect(qpaths, through)
    g["c"], g["m"] = context.collect(paths["photo"], through)
    cov = gaussian.archive(qpaths + paths["photo"], split, "mean", False, meta["bank_sha256"])["joint"] if density else None
    return q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov


class Readout:
    def __init__(self, meta):
        ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
        self.reader = VisualReadouts(ck)
        self.proj = self.reader.visual.proj
        self.visible, self.null = model.subspaces(self.proj)
        self.words = data.word_banks()
        mem = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
        self.white_mu, self.white, _ = geometry(mem["patch"])
        self.a = F.normalize((mem["patch"].cuda()-self.white_mu) @ self.white)
        _, self.am = block.seen_states(meta)
        self.mean = self.am.mean(0, keepdim=True)
        replay = F.normalize(self.am @ self.proj)
        assert float((replay-mem["patch"].cuda()).abs().max()) < 3e-5

    def anchor(self, name, current, v):
        if name == "zero":
            return torch.zeros_like(current)
        if name == "mean":
            return self.mean.expand_as(current)
        if name == "conditional":
            return (30 * (v @ self.a.T)).softmax(1) @ self.am
        if name == "unpaired":
            return (30 * (v @ self.a.T)).softmax(1) @ self.am.roll(971, 0)
        raise ValueError(name)

    def updated(self, x, donor, frame, route, role, sl):
        m = x["m"][sl]
        delta = model.change(m, donor, self.null, frame)
        native = model.output(self.reader, x["c"][sl], m, delta, route)
        off = 100 * ((native - x["u"][sl]) @ self.words[role].T)
        exponent = .5 if role == "source" else 1.
        lex = (x["lex"][sl].clamp_min(1e-35).log() + exponent * off).softmax(1)
        return lex, native, delta


def base_scores(q, g, cov, sl, nq):
    v = q["v"][sl] @ g["v"].T
    b = q["t"][sl] @ g["h"].T
    geom = (b + v) / 2
    if cov is None:
        return geom, geom
    c, inv, ld = cov
    d = gaussian.divergence(inv[:nq][sl], ld[:nq][sl], c[nq:], ld[nq:])
    return geom, geom * (-d).exp()
