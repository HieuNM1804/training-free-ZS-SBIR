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
    N=torch.nn.functional.normalize
    def scope(z):
        a=N(z['a'].double());m=N(z['m'].double())
        b=N(a+(1-(a*m).sum(1,True))*m);assert ((a*b).sum(1)>0).all()
        return a,b
    A,B=scope(Q);C,D=scope(P);v=((1+(C*D).sum(1))/2).sqrt()
    rank=torch.arange(1,len(gl)+1,device='cuda',dtype=torch.double)
    for i in range(0,len(y),80):
        sl=slice(i,i+80);a,b=A[sl],B[sl];same=y[sl,None].cuda()==gl.cuda()
        def ap(s):
            k=s.argsort(dim=1,descending=True,stable=True);z=same.gather(1,k).double()
            return (z*z.cumsum(1)/rank).sum(1)/z.sum(1)
        def opt(lo,hi,u):
            return ap(torch.where(same,torch.maximum(hi,hi/u)+1e-10,torch.minimum(lo,lo/u)-1e-10))
        x=a@C.T;z=a@D.T;one=ap(x);lo,hi=torch.minimum(x,z),torch.maximum(x,z)
        photo=opt(lo,hi,v);q=a;sbest=[];both=[]
        for k in range(1,9):
            t=N(a*(8-k)+b*k);u=((1+(q*t).sum(1,True))/2).sqrt()
            w=t@C.T;j=t@D.T;l,h=torch.minimum(w,j),torch.maximum(w,j)
            sbest.append(opt(torch.minimum(w,x),torch.maximum(w,x),u))
            both.append(opt(torch.minimum(l,lo),torch.maximum(h,hi),u*v))
            q,x,lo,hi=t,w,l,h
        rows.append(torch.stack([one,torch.stack(sbest).amax(0),photo,torch.stack(both).amax(0)],1).cpu())
    x=torch.cat(rows).numpy();print(x.mean(0));assert (x[:,1:]+1e-10>=x[:,:1]).all()
    np.savez_compressed(io.OUT/'cap.npz',x=x,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'arc.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
