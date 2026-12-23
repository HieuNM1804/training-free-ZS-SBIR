"""Compare fixed and writer on the same hit/false-positive pairs, using original KD-SBIR ranks."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import writer, writer_eval

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/loss-change-protocol.md"


def account(sim, hit, equal):
    rank = audit.order(sim).to(device=sim.device, dtype=torch.long)
    order = rank.argsort(1)
    h = hit.gather(1, order)
    same = equal.gather(1, order)
    r = torch.arange(1, h.size(1) + 1, device=sim.device, dtype=torch.double)
    j = h.cumsum(1).double()
    b = r - j
    p = h.sum(1, keepdim=True).double()
    unit = 1 / (p * r)
    rows = []
    for eqpos in (False, True):
        pos = h & (same == eqpos)
        for eqneg in (False, True):
            neg = (~h) & (same == eqneg)
            wrong = neg.cumsum(1) * pos
            rows.append(
                torch.stack(
                    (pos.sum(1) * neg.sum(1), wrong.sum(1), (wrong * unit).sum(1)), 1
                )
            )
    by_pair = torch.stack(rows, 1)
    band = torch.stack(
        [((j * 4 > i * p) & (j * 4 <= (i + 1) * p) & h) for i in range(4)], 2
    )
    by_recall = ((b * unit).unsqueeze(-1) * band).sum(1)
    loss = (h * b * unit).sum(1)
    torch.testing.assert_close(by_pair[:, :, 2].sum(1), loss, atol=1e-11, rtol=0)
    torch.testing.assert_close(by_recall.sum(1), loss, atol=1e-11, rtol=0)
    assert torch.equal(by_pair[:, :, 0].sum(1), p[:, 0] * (h.size(1) - p[:, 0]))
    return (
        by_pair,
        by_recall,
        loss,
        rank.double(),
        j.gather(1, rank - 1),
        b.gather(1, rank - 1),
    )


@torch.inference_mode()
def run(commit):
    io.setup()
    key = "writer"
    q, qm = writer_eval.collect("sketch")
    g, gm = writer_eval.collect("photo")
    assert qm["base_commit"] == gm["base_commit"] == commit
    f = io.OUT / "selection-writer.npz"
    meta = json.loads(f.with_suffix(".json").read_bytes())
    assert (
        meta["sha256"] == io.sha(f)
        and meta["key"] == key
        and meta["inputs"] == [qm, gm]
    )
    _, gl, src = io.labels()
    cls = gl[src]
    with np.load(f) as sm:
        qi = torch.as_tensor(sm["sketch_ids"], device="cuda")
        gi = torch.as_tensor(sm["photo_ids"], device="cuda")
        np.testing.assert_array_equal(sm["class_id"], cls.numpy())
    inputs = [(q[k].cuda(), g[k].cuda()) for k in ("fixed", key)]
    out = {k: [] for k in ("pair", "recall", "terms", "loss")}
    for lo in range(0, len(cls), 64):
        sl = slice(lo, lo + 64)
        hit = cls[sl, None].cuda() == gl.cuda()[None, :]
        equal = qi[sl, None] == gi[None, :]
        first, last = [account(x[sl] @ y.T, hit, equal) for x, y in inputs]
        r0, j0, b0 = first[3:]
        r1, j1, b1 = last[3:]
        factor = hit.double() / (2 * hit.sum(1, keepdim=True) * r0 * r1)
        components = torch.stack(
            ((b1 - b0) * (j0 + j1) * factor, (j0 - j1) * (b1 + b0) * factor), 2
        )
        torch.testing.assert_close(
            components.sum(2),
            hit * (j0 / r0 - j1 / r1) / hit.sum(1, keepdim=True),
            rtol=0,
            atol=1e-12,
        )
        parts = torch.stack(
            [
                (components * (equal == same).unsqueeze(-1)).sum(1)
                for same in (False, True)
            ],
            1,
        )
        torch.testing.assert_close(
            parts.sum((1, 2)), last[2] - first[2], rtol=0, atol=1e-11
        )
        out["terms"].append(parts.cpu())
        for j, k in enumerate(("pair", "recall", "loss")):
            out[k].append(torch.stack([first[j], last[j]], 1).cpu())
        if lo % 4096 == 0:
            print(lo, flush=True)
    dest = io.OUT / "loss-change.npz"
    np.savez_compressed(
        dest,
        **{k: torch.cat(v).numpy() for k, v in out.items()},
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
    )
    files = [
        __file__,
        io.__file__,
        audit.__file__,
        writer.__file__,
        writer.PROTOCOL,
        writer_eval.__file__,
        PLAN,
    ]
    m = {
        "branch": writer.BRANCH,
        "base_commit": commit,
        "seed": 42,
        "split": "sketchy_1",
        "seen": 0,
        "inputs": [qm, gm],
        "sha256": io.sha(dest),
        "gpu": torch.cuda.get_device_name(),
        "selection": meta["sha256"],
        "pairs": ["neither", "negative_only", "positive_only", "both"],
        "steps": ["fixed", "writer"],
        "columns": ["possible", "reversed", "loss"],
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    dest.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", dest.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
