"""Why does retrieval into a frozen bank fail? Post-scoring audit, no changes to any vector."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint
from experiments.ext1_visual_error_audit.mvp import freeze, writer, writer_eval

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/selection-protocol.md"


def observe(role, bank, key):
    data, m = writer_eval.collect(role)
    x = data["fixed"].cuda()
    y = data[key].cuda()
    idx = []
    values = []
    err = 0
    for i in range(0, len(x), 256):
        sl = slice(i, i + 256)
        _, response, p = writer.retrieve(x[sl].double(), bank)
        f = torch.nn.functional.normalize(response, dim=1).float()
        torch.testing.assert_close(y[sl], f, rtol=0, atol=1e-6)
        err = max(err, float((y[sl] - f).abs().max()))
        top, id1 = p.max(1)
        idx.append(id1)
        values.append(
            torch.stack([top, 1 / p.square().sum(1), p.eq(top[:, None]).sum(1)], 1)
        )
    aux = torch.cat(values)
    if key == "writer":
        assert abs(float(aux[:, 1].mean()) - m["effective"]) < 1e-8
    return x, y, torch.cat(idx), aux, m, err


def margins(x, y, gl, src):
    cls = gl[src]
    n = gl.bincount()[cls]
    count = gl.bincount()
    ref = torch.stack([y[gl == i].double().sum(0) for i in range(len(count))])
    full = ref.sum(0)
    source = (x.double() * y[src]).sum(1)
    scores = (x.double() * ref[cls]).sum(1)
    positives = (scores - source) / (n - 1)
    wrong = (x.double() * (full - ref[cls])).sum(1) / (len(y) - n)
    return torch.stack([source, positives, wrong], 1)


@torch.inference_mode()
def run(key, commit):
    io.setup()
    assert key in ("writer", "rotated")
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    index = 0 if key == "writer" else 2
    bank = writer.make_memory(reader)[index]
    x, u, iq, sq, qm, qe = observe("sketch", bank, key)
    y, v, ip, sp, gm, ge = observe("photo", bank, key)
    assert writer.digest(bank) == qm["banks"][index] == gm["banks"][index]
    assert qm["base_commit"] == gm["base_commit"] == commit
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    side = gl.cuda()
    ids = src.cuda()
    labels = cls.cuda()
    fixed = margins(x, y, side, ids)
    score = margins(u, v, side, ids)
    sizes = side.bincount()
    joint = (
        (side * len(bank) + ip)
        .bincount(minlength=25 * len(bank))
        .reshape(25, len(bank))
    )
    paired = (iq == ip[ids]).double()
    same = joint[labels, iq]
    other = (same - paired) / (sizes[labels] - 1)
    wrong = (joint.sum(0)[iq] - same).double() / (len(y) - sizes[labels])
    match = torch.stack([paired, other, wrong], 1)
    path = io.OUT / ("selection-" + key + ".npz")
    np.savez_compressed(
        path,
        source_id=src.numpy(),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        fold=fold,
        sketch_ids=iq.cpu().numpy(),
        photo_ids=ip.cpu().numpy(),
        sketch_stats=sq.cpu().numpy(),
        photo_stats=sp.cpu().numpy(),
        match=match.cpu().numpy(),
        fixed_cos=fixed.cpu().numpy(),
        new_cos=score.cpu().numpy(),
    )
    files = [
        __file__,
        io.__file__,
        writer.__file__,
        writer.PROTOCOL,
        writer_eval.__file__,
        disjoint.__file__,
        freeze.__file__,
        PLAN,
        io.visual.__file__,
    ]
    m = {
        "branch": writer.BRANCH,
        "base_commit": commit,
        "split": "sketchy_1",
        "seen": 0,
        "seed": 42,
        "key": key,
        "inputs": [qm, gm],
        "sha256": io.sha(path),
        "gpu": torch.cuda.get_device_name(),
        "errors": [qe, ge],
        "columns": ["top_probability", "effective", "top_count"],
        "compared": ["source", "same_other", "wrong"],
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", key, len(x), len(y), m["errors"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
