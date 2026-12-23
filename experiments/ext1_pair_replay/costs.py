"""Exact AP attribution for the two already replayed states. No candidate retrieval method."""
import numpy as np
import torch
from experiments.ext1_visual_error_audit import trajectory as tr, capture as io, audit

@torch.inference_mode()
def costs():
    io.setup()
    q,mq=tr.read('sketch','patch')
    g,mg=tr.read('photo','patch')
    _,lab,src=io.labels()
    y=lab[src]
    rng=np.random.default_rng(42)
    fold=torch.zeros(len(lab),dtype=torch.long)
    for c in range(25):
        pool=src[y==c].unique().numpy()
        assert len(pool)==100
        fold[rng.permutation(pool)[:50]]=1
    f=fold[src]
    out=torch.zeros((2,2,2,len(lab)),device='cuda',dtype=torch.float64)
    r=torch.arange(1,len(lab)+1,device='cuda',dtype=torch.float64)
    for i,stage in enumerate([20,22]):
        db=g[stage].cuda()
        for lo in range(0,len(q[22]),64):
            sl=slice(lo,lo+64)
            order=audit.order(q[22,sl].cuda()@db.T).cuda().long().argsort(1)
            hit=lab.cuda()[order]==y[sl,None].cuda()
            weight=hit/(hit.sum(1,keepdim=True)*r)
            pos=weight*(r-hit.cumsum(1))
            neg=(~hit)*weight.flip(1).cumsum(1).flip(1)
            torch.testing.assert_close(pos.sum(1),neg.sum(1),atol=1e-10,rtol=0)
            for b in range(2):
                m=(f[sl]==b).cuda()[:,None]
                for j,v in enumerate([pos,neg]):
                    out[i,b,j].scatter_add_(0,order.flatten(),(m*v).flatten())
        print(stage,100*(1-out[i].sum((0,2))/len(y)),flush=True)
    np.savez(io.OUT/'costs.npz',cost=out.cpu().numpy(),label=lab.numpy(),fold=f.numpy(),
             photo=mg['sha256'],sketch=mq['sha256'],code=io.sha(__file__))

if __name__=='__main__':costs()
