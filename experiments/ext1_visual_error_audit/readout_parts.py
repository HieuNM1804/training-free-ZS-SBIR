"""Partition the frozen Ext-1 patch readout. Never refit or rerank."""

import json
import sys
from pathlib import Path

import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/readout-contrast-audit"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/readout-protocol.md"
TERMS = ("uniform", "shared", "specific")


def parts(values, attention, op):
    # [batch, head, patch, value]. All effects include the original normalization.
    x, a = values.double(), attention.double()
    mean = a.mean(1, keepdim=True)
    u = torch.full_like(a, 1 / 49)
    m = mean.expand_as(a)
    weight = torch.stack((u, m - u, a - m), dim=2)
    block = (weight @ x).transpose(1, 2).flatten(2)
    raw = freeze.linear(block, op)
    length = raw.sum(1, keepdim=True).norm(dim=2, keepdim=True)
    assert length.min() > 0
    return raw / length


@torch.inference_mode()
def run(role, revision):
    io.setup()
    bank, old, op, info = freeze.cached(role)
    op = {k: t.double() for k, t in op.items()}
    out = []
    worst = 0.0
    for j in range(0, len(bank), 128):
        sl = slice(j, j + 128)
        vals, att = bank[sl].cuda(), old["attention"][sl].cuda()
        v = parts(vals, att, op)
        err = (v.sum(1) - old["visual"][sl].cuda()).abs().max()
        worst = max(worst, float(err))
        assert worst < 1e-5 and torch.isfinite(v).all()
        if j == 0:
            torch.testing.assert_close(
                parts(vals[:1], att[:1], op), v[:1], atol=1e-12, rtol=0
            )
            # Uniform weights imply that both contrasts vanish.
            neutral = parts(
                vals[:1], torch.full_like(att[:1], 1 / 49, dtype=torch.double), op
            )
            assert neutral[:, 1:].abs().max() < 1e-12
        out.append(v.cpu())
    path = io.META / ("readout-parts-" + role + ".pt")
    torch.save(torch.cat(out), path)
    m = dict(
        source=io.sha(Path(__file__)),
        plan=io.sha(PLAN),
        cache=info,
        role=role,
        base_commit=revision,
        worst=worst,
        sha256=io.sha(path),
        branch=BRANCH,
        n=len(bank),
    )
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, len(bank), worst, flush=True)


def read(role, revision):
    path = io.META / ("readout-parts-" + role + ".pt")
    m = json.loads(path.with_suffix(".json").read_bytes())
    assert m["sha256"] == io.sha(path) and m["plan"] == io.sha(PLAN)
    assert m["base_commit"] == revision and m["branch"] == BRANCH and m["role"] == role
    assert m["source"] == io.sha(Path(__file__)) and m["worst"] < 1e-5
    ref, meta = freeze.source(role)
    assert m["cache"]["input"] == meta["tensors"][role] and m["cache"][
        "source"
    ] == io.sha(Path(freeze.__file__))
    v = torch.load(path, weights_only=True, map_location="cpu", mmap=True).cuda()
    native = ref["visual"].cuda()
    torch.testing.assert_close(v.sum(1).float(), native, atol=1e-5, rtol=0)
    return native, v, m


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
