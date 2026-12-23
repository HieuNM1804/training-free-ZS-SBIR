"""Photo direction versus photo directional spread, diagnostic only."""
import numpy as np,torch
from torch.nn.functional import normalize
from . import ref_bilinear as bl
from .head_pairs import io

def mat(x):return normalize(bl.signed_root(x.transpose(1,2)@x).flatten(1)).view(-1,512,512)

@torch.inference_mode()
def run():
    io.setup();q,_,log=bl.messages('sketch');m,f,plog=bl.messages('photo')
    _,gl,src=io.labels();y=gl[src];P=normalize(bl.signed_root(f));vlist=[];aux=[];rows=[]
    for i in range(0,len(m),64):
        sl=slice(i,i+64);F=mat(m[sl]).double();p=normalize(P[sl].double())
        v=(F@p[:,:,None]).squeeze(-1);c=(v*p).sum(1);assert c.min()>0
        b=v/c.sqrt()[:,None];r=F-b[:,:,None]*b[:,None,:];assert (r@p[:,:,None]).abs().max()<1e-9
        tr=r.diagonal(dim1=1,dim2=2).sum(1)
        vlist.append(b.float());aux.append(torch.stack([c,b.square().sum(1),tr],1))
    B=torch.cat(vlist);stats=torch.cat(aux);scale=stats[:,1].float();t=stats[:,2].float()
    for i in range(0,len(q),64):
        sl=slice(i,i+64);a=mat(q[sl]);s=[]
        def form(x):return torch.cat([((a@z.T)*z.T).sum(1) for z in x.split(1024)],1)
        full=form(P);ab=form(B);ac=ab+t*(a.diagonal(dim1=1,dim2=2).sum(1,True)-full)/511
        for sim in [full,ab,ab/scale,ac]:
            s.append(bl.score.metrics.evaluate_batch(list(zip(sim.cpu(),y[sl],strict=True)),gl,0,100))
        rows.append(torch.stack(s,1))
    x=torch.cat(rows).numpy();print(x.mean(0,dtype=float),stats.min(0).values)
    np.savez_compressed(io.OUT/'photo_axis.npz',x=x,aux=stats.cpu().numpy(),ref=io.sha(io.OUT/'anchor.npz'),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
