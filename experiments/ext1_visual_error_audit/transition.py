"""Exact AP and source rank contrasts before and after the two writes in block 11."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, trajectory
from experiments.ext1_visual_error_audit.mvp import score

PLAN = ("Follow the last patch-writing block along its natural trajectory. Compare entry, "
        "post-attention, post-MLP. Decompose the change in AP across the block into two sides "
        "using all four endpoint combinations. The mixed combinations are attribution controls. "
        "No selection by class or query, no additional training or score modification.")
PAIRS = {"entry":(20,20), "post_attention":(21,21), "exit":(22,22),
         "sketch_advanced":(22,20), "photo_advanced":(20,22)}


@torch.inference_mode()
def main(group,commit):
    io.setup()
    q,qm = trajectory.read("sketch","patch")
    g,gm = trajectory.read("photo","patch")
    _,gl,src = io.labels()
    cls = gl[src]
    assert len(src)==14179 and len(gl)==17100
    assert [trajectory.STAGES[j] for j in [20,21,22]]==["mlp10","attention11","mlp11"]
    result = {}
    for key in (("entry","post_attention","exit") if group=="natural" else ("sketch_advanced","photo_advanced")):
        l,r = PAIRS[key]
        x,y = q[l].cuda(),g[r].cuda()
        rows = []
        for lo in range(0,len(x),64):
            sl = slice(lo,lo+64)
            s = (x[sl]@y.T).cpu()
            perf = score.evaluate.batched_metrics(s,cls[sl],gl,0,100)
            if lo%4096==0:
                check = score.metrics.evaluate_batch(list(zip(s,cls[sl],strict=True)),gl,0,100)
                torch.testing.assert_close(perf,check,rtol=0,atol=1e-6)
            t = s.gather(1,src[sl,None])
            before = s>t
            tie = s==t
            same = gl[None]==cls[sl,None]
            a,b = before.sum(1),tie.sum(1)
            u,v = (before&same).sum(1),(tie&same).sum(1)
            assert b.min()>0 and v.min()>0
            rows.append(torch.column_stack((perf,a,b,u,v,t[:,0])))
        result[key] = torch.cat(rows).numpy()
        print(key,result[key].mean(0,dtype=float),flush=True)
    f = io.OUT/("transition-"+group+".npz")
    np.savez_compressed(f,**result,source_id=src.numpy(),class_id=cls.numpy(),photo_class=gl.numpy())
    files = [__file__,io.__file__,trajectory.__file__,score.evaluate.__file__,score.metrics.__file__]
    log = dict(split="sketchy_1",seen=0,commit=commit,plan=PLAN,group=group,pairs=PAIRS,
               inputs=[qm,gm],columns=["ap","p100","ahead","tie","ahead_same","tie_same","cosine"],
               sha256=io.sha(f),sources={Path(p).relative_to(io.ROOT).as_posix():io.sha(p) for p in files})
    f.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",group,f.stat().st_size,flush=True)


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2])
