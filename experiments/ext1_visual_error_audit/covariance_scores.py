"""Attribute existing ranking contrasts to the residual, mean product and gate covariance."""
from pathlib import Path
import sys
import json
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, audit, covariance as cov
from experiments.ext1_visual_error_audit.mvp import freeze


def decompose(role, revision):
    path = io.META / ("covariance-" + role + ".pt")
    ref, meta = freeze.source(role)
    m = json.loads(path.with_suffix(".json").read_bytes())
    assert m["role"] == role and m["base_commit"] == revision and m["branch"] == cov.BRANCH
    assert m["sha256"] == io.sha(path) and m["plan"] == io.sha(cov.PLAN)
    assert m["source"] == io.sha(Path(cov.__file__)) and m["reference"] == meta["tensors"][role]
    a = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    v = ref["visual"].cuda()
    parts = a["parts"].cuda()
    torch.testing.assert_close(v, parts.sum(1), rtol=0, atol=1e-5)
    return v, parts, a["cov"].numpy(), m


def contrast(qh, gh, query, weights, scalar):
    # Return an unpooled block matrix per query, with a direct sum check.
    mat = weights @ gh.flatten(1)
    by_term = qh[query] @ mat.reshape(len(query),3,512).transpose(1,2)
    torch.testing.assert_close(by_term.sum((1,2)),scalar,rtol=0,atol=4e-6)
    return by_term


@torch.inference_mode()
def main(commit):
    io.setup()
    q, qh, cq, mq = decompose("sketch", commit)
    g, gh, cg, mg = decompose("photo", commit)
    _, gl, src = io.labels()
    labels = gl[src]
    c = gl.bincount()[labels].cuda().float()[:,None]
    all_g, sr, cl = gl.cuda(),src.cuda(),labels.cuda()
    h = torch.arange(1,len(g)+1,device="cuda",dtype=torch.double)
    costs, totals, table = [], [], []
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
        vals, full = [], []
        for w in (miss,same-miss,target-same,inv):
            scalar = (sim*w).sum(1)
            vals.append(contrast(qh,gh,ix,w,scalar))
            full.append(scalar)
        table.append(torch.stack(vals,1).cpu())
        totals.append(torch.stack(full,1).cpu())
        costs.append(neg.sum(1).cpu())
        if lo%4096==0:
            print(lo,flush=True)
    m = torch.cat(table).double()
    loss = torch.cat(costs)
    print("totals", m.sum((-2,-1)).mean(0).tolist(), flush=True)
    f = io.OUT / "gate-covariance.npz"
    np.savez_compressed(f, class_id=labels.numpy(), source_id=src.numpy(),
                        photo_class=gl.numpy(), loss=loss.numpy(), matrix=m.numpy(),
                        total=torch.cat(totals).numpy(), sketch_cov=cq, photo_cov=cg)
    files = [__file__, io.__file__, audit.__file__, freeze.__file__, cov.__file__,
             cov.PLAN, io.fixed.__file__, io.visual.__file__]
    log = dict(base_commit=commit, branch=cov.BRANCH, split="sketchy_1", seed=42, seen=0,
               sha256=io.sha(f), inputs=[mq, mg], checkpoint=io.visual.CHECKPOINT_SHA,
               gpu=torch.cuda.get_device_name(), coverage=io.COVERAGE,
               terms=["residual", "mean", "covariance"],
               contrasts=["wrong", "category", "source", "inversions"],
               sources={Path(k).relative_to(io.ROOT).as_posix(): io.sha(k) for k in files})
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", f.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
