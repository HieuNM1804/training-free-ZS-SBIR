"""Replay both endpoints and measure how attenuation varies within images. All outputs are per-query sufficient statistics."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import (
    broadcast,
    broadcast_eval,
    bypass,
    bypass_eval,
    freeze,
    mass,
    paths,
    paths_eval,
    repel,
    repel_eval,
    score,
)


def collect(role):
    f = io.META / ("mass-replay-" + role + ".pt")
    m = json.loads(f.with_suffix(".json").read_bytes())
    assert m["role"] == role and m["source"] == io.sha(Path(mass.__file__))
    assert m["plan"] == io.sha(mass.PROTOCOL) and m["sha256"] == io.sha(f)
    assert m["reference"] == freeze.source(role)[1]["tensors"][role]
    values = torch.load(f, weights_only=True, map_location="cpu", mmap=True)
    assert set(values) == set(mass.NAMES)
    previous, pm = repel_eval.collect(role)
    assert m["prior"] == pm["sha256"]
    for k in ("zero", "mask", "fixed"):
        values[k] = previous[k]
    return values, m


@torch.inference_mode()
def run(group, commit):
    io.setup()
    sketches, qm = collect("sketch")
    photos, gm = collect("photo")
    assert qm["base_commit"] == gm["base_commit"] == commit
    _, gl, src = io.labels()
    cls = gl[src]
    assert len(src) == 14179 and len(gl) == 17100
    assert group in ("base", "transfer")
    data = {}
    cases = {
        "base": [
            ["image", "image", "image"],
            ["position", "position", "position"],
            ["head", "head", "head"],
            ["fixed", "fixed", "fixed"],
        ],
        "transfer": [
            ["sketch", "zero", "image"],
            ["photo", "image", "zero"],
            ["mask", "mask", "mask"],
            ["zero", "zero", "zero"],
        ],
    }
    for key, first, second in cases[group]:
        q, g = sketches[first].cuda(), photos[second].cuda()
        rows = []
        for lo in range(0, len(q), 64):
            sl = slice(lo, lo + 64)
            sim = q[sl] @ g.T
            tgt = sim.gather(1, src[sl, None].cuda())
            ahead = (sim > tgt).sum(1)
            tie = (sim == tgt).sum(1)
            cpu = sim.cpu()
            m = score.evaluate.batched_metrics(cpu, cls[sl], gl, 0, 100)
            if lo % 4096 == 0:
                v = score.metrics.evaluate_batch(
                    list(zip(cpu, cls[sl], strict=True)), gl, 0, 100
                )
                torch.testing.assert_close(m, v, rtol=0, atol=1e-6)
            rows.append(
                torch.column_stack((m, ahead.cpu(), tie.cpu(), tgt[:, 0].cpu()))
            )
        a = torch.cat(rows)
        assert (
            a[:, 3].min() >= 1
            and (a[:, 2] + a[:, 3]).max() <= len(gl)
            and torch.isfinite(a).all()
        )
        data[key] = a.numpy()
        print(key, a.double().mean(0).tolist(), flush=True)
    f = io.OUT / ("mass-" + group + ".npz")
    np.savez_compressed(
        f,
        **data,
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
        query_index=np.arange(len(src)),
    )
    files = [
        __file__,
        mass.__file__,
        repel.__file__,
        repel_eval.__file__,
        broadcast_eval.__file__,
        broadcast.__file__,
        paths.__file__,
        paths_eval.__file__,
        bypass_eval.__file__,
        bypass.__file__,
        trajectory.__file__,
        mass.PROTOCOL,
        io.__file__,
        freeze.__file__,
        score.__file__,
        io.fixed.__file__,
        io.visual.__file__,
        score.metrics.__file__,
        score.evaluate.__file__,
    ]
    log = {
        "split": "sketchy_1",
        "seen": 0,
        "group": group,
        "seed": 42,
        "branch": mass.BRANCH,
        "base_commit": commit,
        "sha256": io.sha(f),
        "gpu": torch.cuda.get_device_name(),
        "columns": ["ap", "p100", "ahead", "tie", "cosine"],
        "pairs": cases[group],
        "inputs": [qm, gm],
        "sources": {Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in files},
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "coverage": io.COVERAGE,
    }
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", group, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
