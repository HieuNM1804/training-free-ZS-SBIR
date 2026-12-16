"""Do layout matches help identify the source even with every distractor present?"""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import fields, freeze, score


def layout():
    q, _ = fields.fields("sketch")
    g, _ = fields.fields("photo")
    n = len(g[0])
    pieces = []
    count = torch.cuda.device_count()
    for d in range(count):
        with torch.cuda.device(d):
            pieces.append((d,fields.part(q,slice(None),d),
                           fields.part(g,slice(n*d//count,n*(d+1)//count),d)))
    assert sum(len(item[2][0]) for item in pieces)==17100
    def compute(sl):
        blocks = []
        for d,qd,gd in pieces:
            with torch.cuda.device(d):
                x = fields.part(qd,sl,d)
                blocks.append(torch.cat([fields.tile(x,fields.part(gd,slice(j,j+512),d))
                                         for j in range(0,len(gd[0]),512)],1))
        return torch.cat([b.cpu() for b in blocks],1)
    return compute


def full(sim, gl, src):
    vals = []
    for lo in range(0,len(src),64):
        sl = slice(lo,lo+64)
        x = sim(sl)
        assert x.shape==(len(src[sl]),17100) and torch.isfinite(x).all()
        target = x.gather(1,src[sl,None])
        earlier = x>target
        equal = x==target
        # The two counts see ALL gallery columns, labels only split these
        # precomputed counts after ranking for the conditional comparison.
        a = earlier.sum(1)
        b = equal.sum(1)
        assert b.min()>=1
        same = gl[None,:]==gl[src[sl,None]]
        within_a = (same&earlier).sum(1)
        within_b = (same&equal).sum(1)
        ap = score.evaluate.batched_metrics(x,gl[src[sl]],gl,0,100)
        out = torch.column_stack((a,b,within_a,within_b,target[:,0],ap))
        vals.append(out)
        if lo%4096==0:
            print("scored",lo,flush=True)
    return torch.cat(vals).numpy()


@torch.inference_mode()
def main(commit):
    io.setup()
    _,labels,src = io.labels()
    q = freeze.source("sketch")[0]["visual"].cuda()
    g = freeze.source("photo")[0]["visual"].cuda()
    ref = full(lambda sl:(q[sl]@g.T).cpu(), labels,src)
    print("reference",ref[:,-2:].mean(0,dtype=float),flush=True)
    loc = full(layout(),labels,src)
    print("layout",loc[:,-2:].mean(0,dtype=float),flush=True)
    f = io.OUT/"full-source.npz"
    np.savez_compressed(f,zero=ref,fields=loc,class_id=labels[src].numpy(),
                        source_id=src.numpy(),photo_class=labels.numpy())
    files = [__file__,io.__file__,freeze.__file__,fields.__file__,score.__file__,score.evaluate.__file__]
    meta = dict(split="sketchy_1",seen=0,commit=commit,sha256=io.sha(f),columns=[
                "ahead","tied","ahead_same","tied_same","cosine","ap","p100"],
                sources={Path(p).relative_to(io.ROOT).as_posix():io.sha(p) for p in files})
    f.with_suffix(".json").write_text(json.dumps(meta,indent=2))
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
