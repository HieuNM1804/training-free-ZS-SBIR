"""Ext-1 diagnostic only. No deployment of any reference or label-derived shift."""
import numpy as np
import torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
    io.setup()
    v,old,op,log=freeze.cached('sketch')
    f=old['visual'].cuda();g=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src]; z=y.cuda()
    ids,j=src.unique(return_inverse=True); c=gl[ids].cuda(); j=j.cuda()
    assert torch.all(c.bincount()==100)
    u=[];err=0.
    for l in range(0,len(f),64):
        sl=slice(l,l+64);val=v[sl].cuda()
        q=freeze.pool(val,old['attention'][sl].cuda(),op)
        err=max(err,float((normalize(q)-f[sl]).abs().max()))
        u.append(freeze.linear(val.mean(2).flatten(1),op)/q.norm(dim=1,keepdim=True))
    assert err<1e-6
    u=torch.cat(u).double();n=j.bincount()[j,None]
    t=torch.stack([f.double(),g[src].double(),u,f.double()-u])
    avg=torch.zeros(4,len(ids),512,device='cuda',dtype=torch.double)
    avg.index_add_(1,j,t/n)
    cls=torch.stack([avg[:,c==k].mean(1) for k in range(25)],1)
    a=(cls.sum(1,keepdim=True)-cls[:,c])/24
    e=(a*24+(100*cls[:,c]-avg)/99)/25
    feats={'fixed':f}
    for k,m in enumerate((a,e,2*e-a)):
        for key,vv in zip(('S','P','U','V','D'),(*m,m[0]-m[1])):
            feats[key+str(k)]=normalize((f-vv[j]).float())
    results={}
    for name,h in feats.items():
        rows=[score.evaluate.batched_metrics((h[l:l+64]@g.T).cpu(),y[l:l+64],gl,0,100) for l in range(0,len(f),64)]
        results[name]=torch.cat(rows).numpy()
        print(name,results[name].mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'refshift.npz',**results,code=io.sha(__file__),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
