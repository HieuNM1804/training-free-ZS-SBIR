"""Tie sensitivity of fixed writer scores, computed after scoring, no change to official ranks."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import score, writer, writer_eval

PLAN = (
    "For an unchanged score group with c hits, b misses and j-th hit within the group, "
    "the ranks of that hit are bounded by offset+j and offset+b+j. Summing the contributions "
    "gives sharp AP bounds under arbitrary permutations within exact rescaled FP32 evaluator ties. "
    "No perturbation, deletion or update to rankings, descriptors or benchmark AP."
)


def bounds(sim, cls, gl):
    score, ix = sim.sort(dim=1, descending=True, stable=True)
    hit = gl[ix] == cls[:, None]
    n = hit.sum(1)
    r = torch.arange(1, sim.size(1) + 1, device=sim.device).expand_as(ix)
    update = torch.ones_like(hit)
    update[:, 1:] = score[:, 1:] != score[:, :-1]
    end = torch.ones_like(hit)
    end[:, :-1] = update[:, 1:]
    left = torch.where(update, r, 0).cummax(1).values - 1
    right = torch.where(end, r, sim.size(1)).flip(1).cummin(1).values.flip(1)
    correct = hit.cumsum(1)
    cum = torch.nn.functional.pad(correct, (1, 0))
    prev = cum.gather(1, left)
    group = cum.gather(1, right) - prev
    wrong = right - left - group
    positive_number = correct - prev
    rank_lo = torch.where(hit, left + positive_number, 1)
    rank_hi = rank_lo + wrong
    numerator = correct.double() * hit
    ap_lo = (numerator / rank_hi).sum(1) / n
    ap_hi = (numerator / rank_lo).sum(1) / n
    multi = (hit & (wrong > 0)).sum(1)
    mixed = (update & (wrong > 0) & (group > 0)).sum(1)
    assert torch.all(ap_lo <= ap_hi) and torch.all(n > 0)
    return torch.stack(
        (ap_lo, ap_hi, multi, mixed, update.sum(1), right[:, 0], group[:, 0]), 1
    )


@torch.inference_mode()
def run(key, revision):
    assert key in ("writer", "fixed")
    io.setup()
    q, qm = writer_eval.collect("sketch")
    g, gm = writer_eval.collect("photo")
    assert qm["base_commit"] == gm["base_commit"] == revision
    _, gl, src = io.labels()
    cls = gl[src]
    x, y = q[key].cuda(), g[key].cuda()
    data = []
    for lo in range(0, len(x), 64):
        sl = slice(lo, lo + 64)
        sim = x[sl] @ y.T
        # Match the score grid of batched_metrics, including FP32 rounding and clipping.
        raw = sim.cpu()
        grid = ((raw + 1.0) * 0.5).clamp(min=torch.finfo(raw.dtype).eps, max=1.0)
        band = bounds(grid.cuda(), cls[sl].cuda(), gl.cuda())
        m = score.evaluate.batched_metrics(raw, cls[sl], gl, 0, 100)
        ref = grid.gather(1, src[sl, None])
        target = sim.gather(1, src[sl, None].cuda())
        data.append(
            torch.column_stack(
                [
                    band.cpu(),
                    m,
                    (sim == target).sum(1).cpu(),
                    target[:, 0].cpu(),
                    (grid == ref).sum(1),
                ]
            )
        )
        if lo % 4096 == 0:
            print(key, lo, flush=True)
    a = torch.cat(data)
    assert a.shape == (14179, 12)
    assert (a[:, 0] - a[:, 7]).max() < 2e-5 and (a[:, 7] - a[:, 1]).max() < 2e-5
    f = io.OUT / ("ties-" + key + ".npz")
    np.savez_compressed(
        f,
        value=a.numpy(),
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
    )
    files = [
        __file__,
        io.__file__,
        writer.__file__,
        writer.PROTOCOL,
        writer_eval.__file__,
        score.__file__,
        score.evaluate.__file__,
        score.metrics.__file__,
    ]
    m = {
        "branch": writer.BRANCH,
        "base_commit": revision,
        "split": "sketchy_1",
        "seen": 0,
        "seed": 42,
        "plan": PLAN,
        "key": key,
        "inputs": [qm, gm],
        "sha256": io.sha(f),
        "gpu": torch.cuda.get_device_name(),
        "columns": [
            "minimum",
            "maximum",
            "tied_hits",
            "mixed_groups",
            "distinct",
            "top_ties",
            "top_hits",
            "ap",
            "p100",
            "tie",
            "cosine",
            "official_tie",
        ],
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", key, len(a), a.mean(0).tolist(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
