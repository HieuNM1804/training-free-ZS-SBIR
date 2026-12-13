"""Shared fixed rows and exact replay of the pre-existing B1 and patch baseline."""

from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import gaussian
from experiments.layernorm_fiber import capture
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import TextQuery

data = capture.data
base = data.base


def sources(*paths):
    return data.sources(Path(__file__), Path(capture.__file__), Path(gaussian.__file__),
                        Path(capture.moment.__file__), *paths)


def load(paths, through, bank):
    lookup = {p: i for i, p in enumerate(paths)}
    assert len(lookup) == len(paths)
    done = set()
    fields = {}
    sig = capture.signature()
    for n in range(through):
        names = data.evaluate.read(capture.CACHE / f"chunk-{n:04}.json")
        pairs = [(j, lookup[p]) for j, p in enumerate(names) if p in lookup]
        if not pairs:
            continue
        pack = torch.load(capture.DEST / f"{n:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (data.encode.rows_digest(names), sig, bank)
        src, dst = map(list, zip(*pairs))
        assert done.isdisjoint(dst)
        done.update(dst)
        for k, x in pack["fields"].items():
            if k not in fields:
                fields[k] = torch.empty((len(paths), *x.shape[1:]), dtype=x.dtype)
            fields[k][dst] = x[src]
    assert len(done) == len(paths)
    return fields


def dual_query(q, memory):
    text = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    z = F.normalize(q["u"].double())
    for axis in (text.domain, text.common):
        z = F.normalize(z - (z @ axis) @ axis.T)
    logits = F.normalize((z @ text.input_basis) * text.input_scale) @ text.atoms.T
    val, ids = logits.topk(601, dim=1)
    weights = torch.zeros_like(logits).scatter_(1, ids, (30 * val).softmax(1)).float()
    _, _, dual = geometry(memory["native"])
    return F.normalize(weights @ (text.output_atoms.float() @ dual))


def prepare(split, phase):
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    memory, bank = capture.reference()
    through = data.evaluate.read(capture.CACHE / split / "ready.json")["through_chunk"]
    qpaths = [paths["sketch"][i] for i in idx]
    x = load(qpaths + paths["photo"], through, bank)
    for k in ("c", "m", "mix"):
        q[k], g[k] = x[k][:len(idx)].cuda(), x[k][len(idx):].cuda()
    q["lex"] = F.normalize((q["mix"] * q["b1_p"]).sqrt(), p=1, dim=1)
    g["lex"] = g["p"]
    q["t"] = dual_query(q, memory)
    # Same covariance readout as the locked baseline, in small CPU chunks.
    chunks = [gaussian.codes({k: x[k][i:i+256] for k in capture.COV_FIELDS}, "mean", False)["joint"]
              for i in range(0, len(qpaths) + len(gl), 256)]
    cov = [torch.cat(v).cuda() for v in zip(*chunks, strict=True)]
    return q, g, ql, gl, paths, classes, coverage, idx, meta, err, cov


def similarities(q, g, cov, sl):
    ct, inv, det = cov
    n = len(q["u"])
    divergence = gaussian.divergence(inv[:n][sl], det[:n][sl], ct[n:], det[n:])
    b = q["t"][sl] @ g["h"].T
    v = q["v"][sl] @ g["v"].T
    lexical = q["lex"][sl] @ g["lex"].T
    return b, v, lexical, (-divergence).exp()
