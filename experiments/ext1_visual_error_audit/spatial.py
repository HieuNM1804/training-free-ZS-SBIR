"""Post-ranking spatial diagnostics, restricted to the image-only zero-reference branch."""
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, audit


NAMES = ("edge_centroid","edge_spread","edge_mass","attn_centroid","attn_spread",
         "attn_edge_overlap","head_disagreement","relative_layout","relative_size","relative_attn")
PLAN = ("Two descriptive checks for the zero-data Ext-1 run. For each exact AP inversion, "
        "contrast the wrong photo with the outranked positive, including spatial displacement "
        "from the drawing and spread of their edge distributions. Also measure deviations "
        "across separate drawings of the same physical source. Neither proxy identifies "
        "the actual foreground and neither is used by the scoring path.")


def measure(d):
    a = d["attention"].cuda().double()
    e = d["edge"].cuda().double()
    total = e.sum(1)
    e = torch.where(total[:,None]>0,e/total[:,None].clamp_min(1e-20),torch.full_like(e,1/49))
    m = a.mean(1)
    m = m/m.sum(1,keepdim=True)
    z = torch.arange(-3,4,device="cuda",dtype=torch.double)
    xy = torch.cartesian_prod(z,z)
    def moment(w):
        mean = w@xy
        size = (w@xy.square().sum(1)-mean.square().sum(1)).clamp_min(0).sqrt()
        return mean,size
    ce,re = moment(e)
    ca,ra = moment(m)
    h = (a.sqrt()-m[:,None].sqrt()).square().sum(2).mean(1)*.5
    return torch.stack([ce.norm(dim=-1),re,total,ca.norm(dim=-1),ra,(m*e).sqrt().sum(1),h],1),ce,ca,m,e


@torch.inference_mode()
def run(commit):
    io.setup()
    q,g = io.features("zero")
    v = torch.cat([(t@g.T).cpu() for t in q.split(64)])
    classes,gl,src = io.labels()
    ql = gl[src]
    data = [measure(torch.load(io.META/(r+".pt"),weights_only=True)) for r in ("sketch","photo")]
    (x,ce,ca,m,e),(y,ge,ga,u,l) = data
    qcols = torch.cat([x,(ce-ge[src]).norm(dim=1,keepdim=True),
                       (x[:,1:2]-y[src,1:2]).abs(),(ca-ga[src]).norm(dim=1,keepdim=True)],1)
    c = gl.bincount()[ql].cuda()
    h = torch.arange(1,len(gl)+1,device="cuda",dtype=torch.double)
    hist = []
    for i,z in enumerate(v.split(64)):
        sl = slice(i*64,(i+1)*64)
        n = len(z)
        order = audit.order(z).argsort(1).cuda()
        hits = gl.cuda()[order]==ql[sl,None].cuda()
        # Positive at rank r loses 1/(P*r) to every negative above it.
        costs = (hits/h)/c[sl,None]
        wneg = (~hits)*costs.flip(1).cumsum(1).flip(1)
        wpos = costs*(~hits).cumsum(1)
        torch.testing.assert_close(wneg.sum(1),wpos.sum(1),atol=1e-9,rtol=0)
        controls = torch.stack([torch.cdist(ce[sl],ge),(x[sl,1:2]-y[:,1]).abs(),torch.cdist(ca[sl],ga)],2)
        fields = torch.cat([y.expand(n,-1,-1),controls],2)
        values = fields.gather(1,order[:,:,None].expand(-1,-1,len(NAMES)))
        # Pair-weighted difference, plus a within-query random positive / negative reference.
        d = wneg-wpos
        random = (~hits).double()/(len(gl)-c[sl,None]).double()-hits.double()/c[sl,None].double()
        out = (torch.stack([d,random*wneg.sum(1,keepdim=True)],1)@values)
        hist.append(torch.cat([out.flatten(1),wneg.sum(1,keepdim=True)],1).cpu())
        if i%80==0:
            print(i,flush=True)
    f = io.OUT/"spatial.npz"
    np.savez_compressed(f,features=qcols.cpu().numpy(),comparisons=torch.cat(hist).numpy(),
                        source_id=src.numpy(),class_id=ql.numpy())
    info = dict(commit=commit,split="sketchy_1",plan=PLAN,features=NAMES,sha256=io.sha(f),
                inputs={r:io.sha(io.META/(r+".pt")) for r in ("sketch","photo")},
                heads=12,grid=7,code=io.sha(Path(__file__)),seed=42)
    io.json.dump(info,f.with_suffix(".json").open("w"),indent=2)
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
