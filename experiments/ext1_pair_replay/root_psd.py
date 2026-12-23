"""Positive spectrum control after signed rooting. Diagnostic on Ext-1 only."""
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
        ev,U=torch.linalg.eigh(A.double());e=U[:,:,-1];res=(A.double()@e[:,:,None]).squeeze(2)-ev[:,[-1]]*e
        assert ev[:,-1].min()>0 and res.norm(dim=1).max()<1e-4
        stats.append(torch.stack([ev[:,0],ev[:,-1],ev[:,-2],ev.clamp_max(0).square().sum(1),res.norm(dim=1)],1).cpu())
        pos=(U*ev.clamp_min(0)[:,None])@U.transpose(1,2)
        neg=(U*(-ev).clamp_min(0)[:,None])@U.transpose(1,2)
        assert (pos-neg-A).abs().max()<1e-9
        def scores(mat):return torch.cat([((mat.float()@z.T)*z.T).sum(1) for z in p.split(1024)],1)
        sim=scores(pos);base=scores(A);assert (sim-base-scores(neg)).abs().max()<1e-5
        def gap(x):
            same=gl.cuda()==y[sl,None].cuda()
            return (x*same).sum(1)/same.sum(1)-(x*~same).sum(1)/(~same).sum(1)
        v=bl.score.metrics.evaluate_batch(list(zip(sim.cpu(),y[sl],strict=True)),gl,0,100)
        results.append(torch.column_stack([v,gap(sim).cpu(),gap(base).cpu()]))
    x=torch.cat(results).numpy();a=torch.cat(stats).numpy()
    print(x.mean(0,dtype=float),a.mean(0,dtype=float))
    np.savez_compressed(io.OUT/'root_psd.npz',x=x,eig=a,code=io.sha(__file__),ref=io.sha(io.OUT/'root_rank.npz'),bl=io.sha(bl.__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
