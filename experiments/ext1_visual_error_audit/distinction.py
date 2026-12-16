"""Decompose each original margin change into sketch and photo terms on Sketchy Ext-1."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from experiments.ext1_visual_error_audit import capture as io, trajectory


COLUMNS = ("wrong", "category", "source", "source_cosine", "category_win", "source_win")
PLAN = ("Category margin compares a same-class image other than the source with a random "
        "wrong image. Source margin compares the source with that same alternate positive. "
        "All gallery rows participate. No retrieval scoring rule is selected here.")


def references(g, labels, source, counts):
    # The entire table has already been encoded. Means here are diagnostic summaries only.
    allsum = torch.stack([g[labels==j].sum(0) for j in range(25)])
    actual = g[source]
    own = allsum[labels[source]]
    other = (own-actual)/(counts-1)
    wrong = (allsum.sum(0,keepdim=True)-own)/(len(g)-counts)
    return torch.stack((wrong,other-wrong,actual-other,actual),1)


def below_ties(x, candidates):
    x = x.contiguous()
    vals = candidates.contiguous()
    a = torch.searchsorted(x,vals,right=False,out_int32=True)
    b = torch.searchsorted(x,vals,right=True,out_int32=True)
    return (a+b).double()*.5


def take_wins(scores, indices, src, counts):
    # Restrict the positive sampled for the category probe to non-source matches.
    # Subtract all comparisons to same-class items from rank counts against all images.
    n = scores.shape[1]
    valid = indices>=0
    values = scores.gather(1,indices.clamp_min(0)).masked_fill(~valid,float("inf"))
    same = values.sort(1).values
    other = valid & (indices!=src[:,None])
    target = scores.gather(1,src[:,None])
    conditional = (below_ties(same,target)-.5)/(counts-1)
    full = below_ties(scores.sort(1).values,values)
    won = full-below_ties(same,values)
    between = (won*other).sum(1,keepdim=True)/((counts-1)*(n-counts))
    return torch.cat((between,conditional),1)


def test():
    ids = torch.tensor([[0,1,2,-1],[3,4,5,6]],device="cuda")
    s = torch.tensor([[.5,.5,.7,.3,.6,.5,.7],[.2,.3,.1,.5,.5,.2,.3]],device="cuda")
    src = torch.tensor([0,5],device="cuda")
    v = take_wins(s,ids,src,(ids>=0).sum(1,keepdim=True))
    for k,x in enumerate(s):
        same = (torch.arange(len(x),device=x.device)[:,None]==ids[k]).any(1)
        others = same & (torch.arange(len(x),device=x.device)!=src[k])
        win = (x[:,None]>x).double() + .5*(x[:,None]==x)
        y = torch.stack([win[others][:,~same].mean(),win[src[k],others].mean()])
        torch.testing.assert_close(v[k],y,rtol=0,atol=1e-13)
    torch.testing.assert_close(take_wins(s*0,ids,src,(ids>=0).sum(1,keepdim=True)),
                               torch.full_like(v,.5),atol=1e-13,rtol=0)


def wins(q,g,cols,src,c):
    out = []
    for lo in range(0,len(q),384):
        sl = slice(lo,lo+384)
        sim = q[sl] @ g.T
        out.append(take_wins(sim,cols[sl],src[sl],c[sl]))
    z = torch.cat(out)
    assert (z>=0).all() and (z<=1).all()
    return z

@torch.inference_mode()
def run(kind,commit):
    io.setup()
    test()
    queries, qm = trajectory.read("sketch",kind)
    gallery, gm = trajectory.read("photo",kind)
    assert len(queries)==len(gallery)==(23 if kind=="patch" else 25)
    names, gl, src = io.labels()
    gl, src = gl.cuda(),src.cuda()
    classes = gl[src]
    counts = torch.bincount(gl)
    c = counts[classes,None]
    idx = torch.nn.utils.rnn.pad_sequence([torch.where(gl==k)[0] for k in range(25)],
                                        padding_value=-1,batch_first=True)[classes]
    assert torch.equal((idx>=0).sum(1),c[:,0]) and (idx==src[:,None]).sum().item()==len(src)
    n = torch.bincount(classes)
    def reduce(a):
        return torch.stack([a[classes==j].sum(0) for j in range(25)]).cpu()
    stats, changes = [], []
    worst = 0.
    endpoints = []
    for k,stage in enumerate(trajectory.STAGES[:len(queries)]):
        q,g = queries[k].cuda(),gallery[k].cuda()
        x = q.double()
        r = references(g.double(),gl,src,c)
        margin = (x[:,None,:]*r).sum(2)
        if k==0 and kind=="cls":
            assert float((q-q[0]).abs().max())<1e-6 and float((g-q[0]).abs().max())<1e-6
            auc = torch.full((len(q),2),.5,device=q.device,dtype=torch.double)
        else:
            auc = wins(q,g,idx,src,c)
        assert (margin[:,0:3].sum(1)-margin[:,3]).abs().max()<1e-10
        table = torch.cat((margin,auc),1)
        stats.append(reduce(table))
        if k in (len(queries)-1,22):
            endpoints.append(table.cpu())
        if k:
            sketch = ((x-xprev)[:,None,:]*(r+rprev)*.5).sum(2)
            photo = ((r-rprev)*(x+xprev)[:,None,:]*.5).sum(2)
            worst = max(worst,float((margin-prev-sketch-photo).abs().max()))
            assert worst<1e-10
            changes.append(reduce(torch.stack((sketch,photo),1)))
        xprev,rprev,prev = x,r,margin
        print(kind,stage,table.mean(0).cpu().numpy().round(5),flush=True)
    out = io.OUT/("distinction-"+kind+".npz")
    np.savez_compressed(out,stats=torch.stack(stats).numpy(),parts=torch.stack(changes).numpy(),
                        n=n.cpu().numpy(),last=torch.stack(endpoints).numpy(),
                        source_id=src.cpu().numpy(),class_id=classes.cpu().numpy())
    files = [__file__,trajectory.__file__,io.__file__]
    log = dict(commit=commit,kind=kind,seen=0,split="sketchy_1",columns=COLUMNS,plan=PLAN,
               stages=trajectory.STAGES[:len(queries)],inputs=[qm,gm],worst=worst,
               sources={Path(x).relative_to(io.ROOT).as_posix():io.sha(x) for x in files},sha256=io.sha(out))
    out.with_suffix(".json").write_text(json.dumps(log,indent=2))
    print("ready",kind,out.stat().st_size,worst,flush=True)


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])
