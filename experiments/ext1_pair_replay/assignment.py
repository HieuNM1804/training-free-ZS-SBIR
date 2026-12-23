"""Crossed controls for the fixed prefix, diagnostic only."""
import torch,numpy as np
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score
@torch.inference_mode()
def run():
    io.setup();features=[];hashes=[];err=0.
    for side in ['sketch','photo']:
        V,old,op,log=freeze.cached(side);hashes.append(log['sha256']);out=[]
        for i in range(0,len(V),128):
            sl=slice(i,i+128);a=old['attention'][sl].cuda();v=V[sl].cuda()
            def read(w):return torch.nn.functional.normalize(freeze.pool(v,w,op))
            q=old['visual'][sl].cuda();err=max(err,(q-read(a)).abs().max().item())
            out.append(torch.stack([read(torch.ones_like(a)/49),read(a.mean(1,True).expand_as(a)),q]))
        features.append(dict(zip('uma',torch.cat(out,1))))
    assert err<1e-5
    Q,P=features;_,gl,src=io.labels();y=gl[src];rows=[]
    ids=src.unique().cuda();L=gl.cuda();j=torch.arange(len(gl),device='cuda')
    for tag in ['mm','ma','am','aa']:
        q,p=tag
        loc=torch.searchsorted(ids,src.cuda());assert torch.equal(ids[loc],src.cuda())
        t=(Q[q].double()@P[p][ids].double().T);cnt=loc.bincount()[loc].double()
        margins=t.gather(1,loc[:,None])-t
        # Accumulate per ordered class pair. Never form a global N by N array.
        sums=[];L=y.cuda();ref=loc[None,:]
        eye=torch.arange(25,device='cuda')[:,None];lab=(eye==L).double().T
        for k in range(25):
            u=(L==k).nonzero().flatten();a=margins[u][:,loc];b=margins[:,loc[u]].T
            pair=(a+b)*.5
            weights=(loc[u,None]!=ref)/(cnt[u,None]*cnt[None,:])
            v=torch.stack([torch.ones_like(a),a,pair,(a.sign()+1)*.5,(pair.sign()+1)*.5,((a-b)*.5).square(),pair.square()])
            sums.append((v*weights).sum(1)@lab)
        rows.append(torch.stack(sums).cpu().numpy())
    x=np.stack(rows);print(x.shape,x.diagonal(axis1=1,axis2=3).sum(-1))
    np.savez_compressed(io.OUT/'assignment.npz',x=x,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'route_race.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
