"""GMP (Murray & Perronnin, CVPR 2014, Eq. 5–6) with one-image CLIP attention mass."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/sbir-mass-gmp"
PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/gmp-protocol.md"
NAMES = ("fixed", "uniform", "rhs", "weighted")


def solve(a, b):
    # Kaggle T4 lacks the required batched CUDA linear-solve kernel.
    y = np.linalg.solve(a.cpu().numpy(), b.cpu().numpy())
    return torch.from_numpy(y).to(a.device)


def closed(x, weight, target):
    # Multiple right-hand sides can share a single 49 x 49 solve.
    root = weight.sqrt().unsqueeze(-1)
    a = root * x
    gram = a @ a.transpose(1, 2) + torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    coeff = solve(gram, root * target)
    f = a.transpose(1, 2) @ coeff
    resid = x.transpose(1, 2) @ (weight.unsqueeze(-1) * (x @ f - target)) + f
    return f, resid.abs().max()


def descriptors(value, attention, op, check=False):
    mass = attention.double().mean(1)
    assert mass.min() > 0
    cond = attention.double() / mass[:, None, :]
    message = (value.double() * cond[..., None]).transpose(1, 2).flatten(2)
    raw = freeze.linear(message, op)
    rms = (raw.square().sum(-1) * mass).sum(1).sqrt()
    assert rms.min() > 0
    x = raw / rms[:, None, None]
    w = 49 * mass
    unit = torch.ones_like(w)
    control, err1 = closed(x, unit, torch.stack([unit, w], 2))
    candidate, err2 = closed(x, w, unit.unsqueeze(-1))
    if check:
        # Verify the dual solution against a direct feature-space system.
        small = x[:3]
        xtw = small.transpose(1, 2) * w[:3, None, :]
        direct = solve(xtw @ small + torch.eye(512, device=x.device, dtype=x.dtype),
                                    xtw.sum(-1, keepdim=True))
        torch.testing.assert_close(candidate[:3], direct, rtol=1e-9, atol=1e-10)
        # Algebraic test on the local descriptors, with no extra images or rankings.
        split_x = torch.cat((small[:, :1], small), dim=1)
        split_w = torch.cat((w[:3, :1]/2, w[:3, :1]/2, w[:3, 1:]), dim=1)
        split, _ = closed(split_x, split_w, torch.ones_like(split_w).unsqueeze(-1))
        torch.testing.assert_close(split, direct, rtol=1e-9, atol=1e-10)
        solo, _ = closed(x[:1], w[:1], unit[:1, :, None])
        torch.testing.assert_close(solo, candidate[:1], rtol=1e-9, atol=1e-10)
    f = torch.cat((x.transpose(1, 2) @ mass[:, :, None], control, candidate), dim=2)
    return F.normalize(f, dim=1).float(), torch.maximum(err1, err2)


@torch.inference_mode()
def run(role, revision):
    io.setup()
    values, old, op, info = freeze.cached(role)
    op = {k: v.double() for k, v in op.items()}
    blocks = []
    worst, residual = 0., 0.
    for i in range(0, len(values), 128):
        sl = slice(i, i+128)
        f, err = descriptors(values[sl].cuda(), old["attention"][sl].cuda(), op, i == 0)
        torch.testing.assert_close(f.norm(dim=1), torch.ones_like(f[:, 0]), rtol=0, atol=1e-5)
        blocks.append(f.cpu())
        worst = max(worst, float((blocks[-1][:, :, 0] - old["visual"][sl]).abs().max()))
        residual = max(residual, float(err))
        assert worst < 1e-5 and residual < 1e-7, (worst, residual)
        if i % 4096 == 0:
            print(role, i, worst, residual, flush=True)
    out = torch.cat(blocks)
    path = io.META / ("gmp-" + role + ".pt")
    # Use stored native descriptors after verifying reconstruction. Avoid tie drift.
    desc = {k: out[:, :, j].contiguous() for j, k in enumerate(NAMES)}
    desc["fixed"] = old["visual"].contiguous()
    torch.save(desc, path)
    m = dict(source=io.sha(Path(__file__)), plan=io.sha(PROTOCOL), reference=info["input"],
             worst=worst, residual=residual, cache=info, n=len(out), sha256=io.sha(path),
             role=role, base_commit=revision, branch=BRANCH)
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, len(out), worst, residual, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(sys.argv[1], sys.argv[2])
