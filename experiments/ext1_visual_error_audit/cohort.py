"""Where is AP recovered? Attribute frozen rankings to gallery rows without any score edits."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, coordinates, crossed, disjoint
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import bilinear, freeze, routed

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/cohort-protocol.md"


def matrices():
    m, q, qm = bilinear.messages("sketch")
    ph, meta = freeze.source("photo")
    assert qm["input"] == meta["tensors"]["sketch"]
    g = ph["visual"].cuda()

    def score(key, sl):
        if key == "global":
            return (q[sl] @ g.T).square()
        if key == "native_global":
            return coordinates.root_global(q[sl], g)
        assert key == "published_sketch"
        return bilinear.similarity(
            key, m[sl], q[sl], None, g, None, None, None, None, None
        )

    return score, meta["tensors"]


def vectors():
    q, _, qm = routed.features("sketch")
    g, _, pm = routed.features("photo")

    def score(key, sl):
        return q[key][sl] @ g[key].T

    return score, {"sketch": qm["reference"], "photo": pm["reference"]}


def costs(s, gu, ql):
    rank = audit.order(s).to("cuda", dtype=torch.long)
    hit = gu[rank.argsort(1)] == ql[:, None]
    p = hit.sum(1, keepdim=True)
    r = torch.arange(1, len(gu) + 1, device="cuda", dtype=torch.double)
    cost = hit / (p * r)
    pos = cost * (r - hit.cumsum(1))
    neg = (~hit) * cost.flip(1).cumsum(1).flip(1)
    torch.testing.assert_close(pos.sum(1), neg.sum(1), atol=1e-10, rtol=0)
    return (pos + neg).gather(1, rank - 1), pos.sum(1)


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in crossed.KEYS
    score, tensors = (vectors if role == "vectors" else matrices)()
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    groups = cls + 25 * torch.tensor(fold)[src]
    group = groups.cuda()
    sums, loss = [], []
    for key in crossed.KEYS[role]:
        records = []
        acc = torch.zeros(50, len(gl), device="cuda", dtype=torch.double)
        for lo in range(0, len(cls), 64):
            sl = slice(lo, lo + 64)
            s = score(key, sl)
            table, gap = costs(s, gl.cuda(), cls[sl].cuda())
            acc.index_add_(0, group[sl], table)
            records.append(gap.cpu())
            if lo % 8192 == 0:
                print(key, lo, flush=True)
        loss.append(torch.cat(records).numpy())
        sums.append(acc.view(2, 25, len(gl)).cpu().numpy())
    f = io.OUT / ("cohort-" + role + ".npz")
    np.savez_compressed(
        f,
        sums=np.stack(sums),
        loss=np.stack(loss),
        fold=fold,
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
        query_index=np.arange(len(src)),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        audit.__file__,
        coordinates.__file__,
        crossed.__file__,
        disjoint.__file__,
        freeze.__file__,
        bilinear.__file__,
        routed.__file__,
        io.fixed.__file__,
    ]
    m = {
        "branch": crossed.BRANCH,
        "base_commit": commit,
        "seed": 42,
        "seen": 0,
        "split": "sketchy_1",
        "keys": crossed.KEYS[role],
        "gpu": torch.cuda.get_device_name(),
        "role": role,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": tensors,
        "coverage": io.COVERAGE,
        "sha256": io.sha(f),
        "sources": {Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in files},
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
