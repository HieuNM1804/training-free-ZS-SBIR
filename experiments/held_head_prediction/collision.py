"""Separate anchor-reuse effects from across-anchor agreement at equal prediction."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.held_head_prediction import study
from experiments.layernorm_fiber import routes

data = study.data
common = study.common


def weights(x, memory):
    z = F.normalize(x - memory.mean, dim=2)
    similarity = z.transpose(0, 1) @ memory.context.transpose(1, 2)
    other = 1 - torch.eye(memory.heads, device=x.device)
    logits = (other @ similarity.flatten(1)).reshape_as(similarity) * memory.temperature
    return logits.softmax(dim=2)


def describe(x, memory, out):
    # For each head, remove the i == j terms analytically from expected
    # anchor inner products. These are row identities, never content hashes.
    maps = defaultdict(list)
    for part in x.split(64):
        w = weights(part, memory)
        predicted = w @ memory.residual
        length = predicted.norm(dim=2, keepdim=True).clamp_min(1e-8)
        maps["pred"].append(F.normalize(predicted, dim=2).transpose(0, 1).flatten(1))
        maps["raw"].append(F.normalize(part - memory.mean, dim=2).flatten(1))
        maps["dominant"].append(w.argmax(2).T)
        maps["concentration"].append(w.square().sum(2).mean(0))
        if out:
            maps["self"].append((w * memory.residual.norm(dim=2)[:, None, :] / length).transpose(0, 1))
    return {k: torch.cat(v) for k, v in maps.items()}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    memory = study.reference(meta)
    through = data.evaluate.read(study.CACHE / split / "ready.json")["through_chunk"]
    left = study.load_heads([paths["sketch"][j] for j in idx], through)
    right = study.load_heads(paths["photo"], through)
    a = describe(left, memory, True)
    b = describe(right, memory, False)
    scores = defaultdict(list)
    details = defaultdict(list)
    diag = []
    # Keep the 4096 coordinates in reference order for each of the 12 heads.
    # Compute a single gallery chunk at a time to bound GPU memory use.
    a_flat = a["self"].flatten(1)
    for j in range(0, len(right), 256):
        y = describe(right[j:j+256], memory, True)
        diag.append((a_flat @ y["self"].flatten(1).T) / memory.heads)
    shared = torch.cat(diag, dim=1)
    explicit = 0.
    for i in range(0, len(left), 64):
        sl = slice(i, i + 64)
        pred = a["pred"][sl] @ b["pred"].T / memory.heads
        raw = a["raw"][sl] @ b["raw"].T / memory.heads
        same = shared[sl]
        different = pred - same
        if i == 0:
            # Check the exact diagonal self-term using one query/photo and
            # explicit pairwise products on every anchor in a head.
            l = weights(left[:1], memory)
            r = weights(right[:1], memory)
            expected = []
            for h in range(memory.heads):
                lv = l[h, 0, :, None] * memory.residual[h]
                rv = r[h, 0, :, None] * memory.residual[h]
                dot = lv @ rv.T
                expected.append((dot.sum() - dot.diagonal().sum()) / (lv.sum(0).norm() * rv.sum(0).norm()))
            explicit = abs(float(torch.stack(expected).mean() - different[0, 0]))
            assert explicit < 2e-5
        for key, val in (("direct", raw), ("predict", pred), ("self", same), ("cross", different)):
            # Only the signed separated diagnostic terms may exceed a cosine.
            if key in ("self", "cross"):
                val = val / (1 + val.abs())
            scores[key].append(data.metric(val, ql[sl], gl, split, canonical=i == 0))
        same_class = (ql[sl, None] == gl[None, :]).cuda()
        dominant = (a["dominant"][sl, None, :] == b["dominant"][None, :, :]).float().mean(2)
        for key, matrix in (("raw", raw), ("pred", pred)):
            hard = matrix.masked_fill(same_class, -torch.inf).topk(100, dim=1).indices
            for feature, statistic in (("shared", same), ("dominant", dominant), ("different", different)):
                high = statistic.gather(1, hard).mean(1)
                rest = (statistic * ~same_class).sum(1) / (~same_class).sum(1)
                pos = (statistic * same_class).sum(1) / same_class.sum(1)
                details[key + "/" + feature].append(torch.stack((high, rest, pos), dim=1).cpu())
    array = {"contrast/" + k: torch.cat(v).numpy() for k, v in details.items()}
    means = {k: v.mean(0, dtype=float).tolist() for k, v in array.items()}
    contrast = {}
    for k, v in array.items():
        contrast[k] = [b / 100 for b in data.base.ci(v[:, 0], v[:, 2], ql.numpy())]
    source = common.sources(Path(__file__), Path(study.__file__), Path(study.prediction.__file__),
                            Path(study.capture.__file__), Path(study.capture.heads.__file__))
    data.save("collision", split, scores, ql, gl, idx, cls, coverage, meta, source,
              dict(phase="pilot", diagnostic_only=True, b1_replay=err, contrasts=means,
                   bootstrap_hard_minus_positive=contrast, explicit_error=explicit,
                   columns=["top100_other", "all_other", "same_class"],
                   concentration=[float(a["concentration"].mean()), float(b["concentration"].mean())]), array)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
