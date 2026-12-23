"""Post-ranking variance and signed margins, Sketchy Ext-1 only. No descriptor changes."""
from pathlib import Path
import json
import sys
import torch
import numpy as np

from experiments.ext1_visual_error_audit import capture as io, trajectory, audit
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/gap-protocol.md"


def groups(x, ids, counts):
    return x.new_zeros(len(counts), x.size(-1)).index_add_(0, ids, x)


def moments(q, y, sid, cl, ns, nc):
    d = q-y
    s = (groups(d, sid, ns)/ns[:, None])[sid]
    sums = groups(d, cl, nc)
    c = (sums/nc[:, None])[cl]
    parts = torch.stack([y, d-s, s-c, c], dim=1)
    by_q = torch.stack([v.square().sum(1) for v in (d, d-s, s-c, c)], dim=1)
    e = groups(by_q, cl, nc)
    torch.testing.assert_close(e[:, 0], e[:, 1:].sum(1), atol=1e-9, rtol=1e-10)
    torch.testing.assert_close(q, parts.sum(1), atol=1e-12, rtol=0)
    return e, sums, parts


def margins(q, g, gl, src, labels, parts, sums, nc):
    c = gl.bincount()[labels].cuda().float()[:,None]
    all_g, sr, cl = gl.cuda(),src.cuda(),labels.cuda()
    h = torch.arange(1,len(g)+1,device="cuda",dtype=torch.double)
    costs, totals, table, cross = [], [], [], []
    for lo in range(0,len(q),64):
        ix = torch.arange(lo,min(lo+64,len(q)),device="cuda")
        sim = q[ix] @ g.T
        rank = audit.order(sim).cuda().long()
        order = rank.argsort(1)
        hit = all_g[None,:]==cl[ix,None]
        hits = hit.gather(1,order)
        cost = (hits/h)/c[ix]
        neg = (~hits)*cost.flip(1).cumsum(1).flip(1)
        pos = cost*(~hits).cumsum(1)
        torch.testing.assert_close(neg.sum(1),pos.sum(1),atol=1e-9,rtol=0)
        inv = (neg-pos).gather(1,rank-1).float()
        miss = (~hit).float()/(len(g)-c[ix])
        target = torch.zeros_like(sim).scatter_(1,sr[ix,None],1.)
        same = (hit.float()-target)/(c[ix]-1)
        # All comparisons refer to the original ranking only.
        contrasts = torch.stack((miss, same-miss, target-same, inv), 1)
        v = (contrasts.double().flatten(0, 1) @ g.double()).view(len(ix), 4, -1)
        by_term = v @ parts[ix].transpose(1, 2)
        full = (contrasts * sim[:, None]).sum(-1)
        torch.testing.assert_close(by_term.sum(-1), full.double(), rtol=0, atol=4e-6)
        table.append(by_term)
        cross.append(v)
        totals.append(full.cpu())
        costs.append(neg.sum(1).cpu())
        if lo % 4096 == 0:
            print("ranking", lo, flush=True)
    vals = torch.cat(table)
    vsums = groups(torch.cat(cross).flatten(1), cl, nc).view(25, 4, -1)
    inner = torch.einsum("id,jkd->kij", sums, vsums)
    return dict(loss=torch.cat(costs).numpy(), total=torch.cat(totals).numpy(),
                inner=inner.cpu().numpy(),
                by_class=groups(vals.flatten(1), cl, nc).view(25, 4, 4).cpu().numpy())


@torch.inference_mode()
def run(kind, revision):
    io.setup()
    assert kind in ("patch", "cls")
    qt, qm = trajectory.read("sketch", kind)
    gt, gm = trajectory.read("photo", kind)
    _, gl, src = io.labels()
    labels = gl[src]
    cl = labels.cuda()
    _, sid = src.cuda().unique(return_inverse=True)
    ns, nc = sid.bincount().double(), cl.bincount().double()
    assert len(ns) == 2500 and len(nc) == 25 and (ns == 1).sum() == 1
    assert len(qt) == len(gt) == (23 if kind == "patch" else 25)
    energies, gram, extra = [], [], {}
    for q, g in zip(qt, gt):
        e, sums, parts = moments(q.cuda().double(), g.cuda().double()[src.cuda()], sid, cl, ns, nc)
        energies.append(e)
        gram.append(sums @ sums.T)
    if kind == "patch":
        q, g = io.features("zero")
        torch.testing.assert_close(q, qt[-1].cuda(), rtol=0, atol=1e-6)
        torch.testing.assert_close(g, gt[-1].cuda(), rtol=0, atol=1e-6)
        _, sums, parts = moments(q.double(), g.double()[src.cuda()], sid, cl, ns, nc)
        extra = margins(q, g, gl, src, labels, parts, sums, nc)
    f = io.OUT / ("gap-" + kind + ".npz")
    np.savez_compressed(f, class_id=labels.numpy(), source_id=src.numpy(), photo_class=gl.numpy(),
                        energy=torch.stack(energies).cpu().numpy(), gram=torch.stack(gram).cpu().numpy(),
                        **extra)
    files = [__file__, io.__file__, audit.__file__, trajectory.__file__, freeze.__file__, PLAN]
    log = dict(branch="research/sbir-gate-covariance", base_commit=revision, split="sketchy_1",
               seen=0, seed=42, kind=kind, inputs=[qm, gm], sha256=io.sha(f),
               coverage=io.COVERAGE, stages=trajectory.STAGES[:len(qt)],
               gpu=torch.cuda.get_device_name(), checkpoint=io.visual.CHECKPOINT_SHA,
               energy=["all", "drawing", "source", "class_including_common"],
               contrasts=["wrong", "category", "source", "inversions"],
               terms=["photo", "drawing", "source", "class_including_common"],
               sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in files})
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", kind, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
