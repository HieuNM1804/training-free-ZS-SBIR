"""Fixed source-vs-other diagnostics after retrieval, for Sketchy Ext-1 only."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import coverage, detail, fields, freeze

COLUMNS = ("source_cos", "other_same_class_cos", "pair_margin", "source_percentile",
           "source_top1", "source_top10")


def replay(role, change=None):
    if change is None:
        return freeze.source(role)[0]["visual"].cuda()
    table, old, op, _ = freeze.cached(role)
    parts = []
    for lo in range(0, len(table), 256):
        sl = slice(lo,lo+256)
        v, a, g = table[sl].cuda(), old["attention"][sl].cuda(), old["edge"][sl].cuda()
        desc, _ = change(v,a,g,op,freeze.pool(v,a,op))
        parts.append(F.normalize(desc,dim=1))
    return torch.cat(parts)


def scalar(x, y):
    return lambda i,j: x[i] @ y[j].T


def multi(role):
    f = io.META/("multiplicity-"+role+".pt")
    log = json.loads(f.with_suffix(".json").read_bytes())
    assert io.sha(f)==log["sha256"]
    return torch.load(f, weights_only=True, map_location="cpu").cuda()


def measure(scorer, gl, src):
    # All gallery entries of the true class remain. Ties get fractional credit.
    # No scores from this diagnostic are used for category retrieval.
    y = torch.empty(len(src),len(COLUMNS),dtype=torch.float64,device="cuda")
    ids = torch.arange(len(src),device="cuda")
    same = gl[src]
    for label in range(25):
        photos = torch.where(gl == label)[0]
        assert 378 <= len(photos) <= 800
        for q in ids[same==label].split(64):
            s = scorer(q,photos).double()
            col = torch.searchsorted(photos, src[q])
            assert torch.equal(photos[col], src[q])
            target = s.gather(1,col[:,None])
            other = (s.sum(1,keepdim=True)-target)/(len(photos)-1)
            ahead = (s > target).double().sum(1,keepdim=True)
            tied = (s == target).double().sum(1,keepdim=True)
            win = 1 - (ahead + (tied-1)*.5)/(len(photos)-1)
            out = [target,other,target-other,win]
            for k in (1,10):
                out.append(((k-ahead)/tied).clamp(0,1))
            y[q] = torch.cat(out,1)
    assert y.isfinite().all() and (y[:,3:]>=0).all() and (y[:,3:]<=1).all()
    return y.cpu().numpy()


@torch.inference_mode()
def main(commit):
    io.setup()
    q, g = replay("sketch"), replay("photo")
    _,gl,src = io.labels()
    gl, src = gl.cuda(), src.cuda()
    vals = {}
    for name, fn in (("zero",lambda:scalar(q,g)), ("coverage",lambda:scalar(replay("sketch",coverage.apply),g)),
                     ("detail",lambda:scalar(q,replay("photo",detail.apply))),
                     ("multiplicity",lambda:scalar(multi("sketch"),multi("photo")))):
        vals[name] = measure(fn(),gl,src)
        print(name,vals[name].mean(0),flush=True)
    qf, qlog = fields.fields("sketch")
    gf, glog = fields.fields("photo")
    def region(qs, gs):
        return fields.tile(tuple(x[qs] for x in qf),tuple(x[gs] for x in gf))
    vals["fields"] = measure(region,gl,src)
    print("fields",vals["fields"].mean(0),flush=True)
    f = io.OUT/"source-discrimination.npz"
    np.savez_compressed(f,**vals,source_id=src.cpu().numpy(),class_id=gl[src].cpu().numpy())
    modules = [__file__, io.__file__, coverage.__file__, coverage.model.__file__, detail.__file__,
               fields.__file__, freeze.__file__]
    meta = dict(columns=COLUMNS,split="sketchy_1",seen=0,commit=commit,sha256=io.sha(f),
                sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in modules},
                multi={r:io.sha(io.META/("multiplicity-"+r+".pt")) for r in ("sketch","photo")})
    f.with_suffix(".json").write_text(json.dumps(meta,indent=2))
    print("ready source diagnostic",flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
