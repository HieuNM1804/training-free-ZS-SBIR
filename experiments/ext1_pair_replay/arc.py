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
    loc=torch.searchsorted(ids,src.cuda());assert torch.equal(ids[loc],src.cuda())
    q,r=np.linalg.qr(np.random.default_rng(42).normal(size=(512,512)))
    R=torch.tensor(q*np.sign(r.diagonal()),device='cuda');assert (R@R.T-torch.eye(512,device='cuda')).abs().max()<1e-10
    def split(z):
        m=z['m'].double();d=z['a'].double()-m;r=m*(d*m).sum(1,True);t=d-r
        assert (r+m*d.square().sum(1,True)/2).abs().max()<1e-6
        return torch.stack([m,r,t,t@R],1)
    f=split(Q);q=f.new_zeros(len(ids),4,512).index_add_(0,loc,f)/loc.bincount()[:,None,None]
    p=split(P)[ids];C=torch.nn.functional.one_hot(L[ids],25).double()
    # Direct summation over each ordered pair of source IDs, diagonal terms zero.
    for u in q.transpose(0,1):
        cols=[]
        for w in p.transpose(0,1):
            t=u@w.T;cols.append(C.T@(t.diag()[:,None]-t)@C)
        rows.append(torch.stack(cols))
    x=torch.stack(rows).cpu().numpy();print(x.trace(axis1=2,axis2=3)/247500)
    np.savez_compressed(io.OUT/'arc.npz',x=x,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'assignment.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
