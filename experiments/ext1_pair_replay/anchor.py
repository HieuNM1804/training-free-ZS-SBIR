"""Anchored rank-one diagnostic after signed rooting. Diagnostic on Ext-1 only."""
import torch,numpy as np
from experiments.ext1_visual_error_audit.mvp import bilinear as bl
from .head_pairs import io,freeze
from torch.nn.functional import normalize

@torch.inference_mode()
def run():
    io.setup();ref=io.OUT/'bilinear-base.npz';assert io.sha(ref)=='44445c4994a9ffcd942a7d01dbbebe439f0b862049b21993b3be90c5174514fd'
    assert io.sha(bl.__file__)=='14dfb12c3b2ccfe674292c54f487ef84853c81a62b7c03fbde28522a1ecd30a1'
    q,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda();p=normalize(bl.signed_root(g))
    data=np.load(ref);_,gl,src=io.labels();y=gl[src];stats=[];results=[]
    for i in range(0,len(q),64):
        sl=slice(i,i+64);t=q[sl];A=normalize(bl.signed_root(t.transpose(1,2)@t).flatten(1)).view(-1,512,512)
        assert (A-A.transpose(1,2)).abs().max()==0
        u=normalize(bl.signed_root(f[sl]).double());v=(A.double()@u[:,:,None]).squeeze(-1)
        c=(u*v).sum(1);tr=A.double().diagonal(dim1=1,dim2=2).sum(1)
        assert (c>0).all(),(c.min(),(c<=0).sum())
        trace=tr-v.square().sum(1)/c
        assert ((v[:,:,None]*(v*u).sum(1)[:,None,None]/c[:,None,None])-v[:,:,None]).abs().max()<1e-10
        stats.append(torch.stack([c,trace],1).cpu())
        B=(v@p.double().T).square()/c[:,None]
        C=B+trace[:,None]*(p.double().square().sum(1)-(u@p.double().T).square())/511
        rows=[]
        for sim in (B.float(),C.float()):
            top=(sim.argsort(dim=1,descending=True,stable=True)[:,:10]==src[sl,None].cuda()).any(1)
            metric=bl.score.metrics.evaluate_batch(list(zip(sim.cpu(),y[sl],strict=True)),gl,0,100)
            rows.append(torch.column_stack([metric,top.cpu()]))
        results.append(torch.stack(rows,1))
    x=torch.cat(results).numpy();a=torch.cat(stats).numpy();print(x.mean(0,dtype=float),a.min(0))
    np.savez_compressed(io.OUT/'anchor.npz',x=x,aux=a,code=io.sha(__file__),ref=io.sha(io.OUT/'root_rank.npz'),bl=io.sha(bl.__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
