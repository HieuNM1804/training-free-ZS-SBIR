import numpy as np
import torch
from .head_pairs import io,freeze

def col(x):return x.unsqueeze(-1)
def norm(A,x):return ((x@A)*x).sum(-1)

def residual(D,u,M):
    B=D@M
    x=D@col(u)
    z=torch.linalg.solve((B@D.mT).cpu(),x.cpu()).to(D.device)
    return u-(B.mT@z).squeeze(-1),(x*z).sum((-2,-1))

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch')
    op={k:t.double() for k,t in op.items()};I=torch.eye(512,dtype=torch.double,device='cuda')
    X=[];err=0.
    for i in range(0,len(v),96):
        sl=slice(i,i+96);t=v[sl].cuda().double();q=freeze.pool(t,old['attention'][sl].cuda().double(),op)
        a=freeze.linear(t.transpose(1,2).flatten(2),op)/q.norm(dim=-1)[:,None,None]
        u=freeze.linear(t.mean(2).flatten(1),op)/q.norm(dim=-1,keepdim=True)
        err=max(err,float((a.mean(1)-u).abs().max()));X.append(a)
    X=torch.cat(X);U=X.mean(1);bs=[]
    for a in X.split(192):
        D=a[:,:48]-a[:,48:];b,_=residual(D,a.mean(1),I);bs.append(b)
        err=max(err,float(((a@col(b))/b.square().sum(-1)[:,None,None]-1).abs().max()))
    B=torch.cat(bs)
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    def mean(z):
        a=z.new_zeros(len(ids),512);a.index_add_(0,j,z/j.bincount()[j,None]);h=torch.stack([a[c==k].mean(0) for k in range(25)])
        return ((h.sum(0)-h[c]+(100*h[c]-a)/99)/25)[j]
    target=mean(U);L=mean(B)
    g=freeze.source('photo')[0]['visual'].cuda().double();g=g-g.mean(0);H=g.T@g/len(g)
    ev=torch.linalg.eigvalsh(H.cpu());assert ev[0]>0
    results=[]
    for A in (H,I):
        M=torch.linalg.inv(A.cpu()).to(A.device);parts=[]
        for a,t in zip(X.split(192),target.split(192)):
            D=a[:,:48]-a[:,48:];v0,e=residual(D,t,M);parts.append(e)
            err=max(err,float((D@col(v0)).abs().max()),float((e-norm(A,t-v0)).abs().max()))
        results.append(torch.stack([norm(A,x) for x in (target,B-target,U-B-target,L-target,B-L,B)]+[torch.cat(parts)]))
    assert err<1e-6,err
    np.savez_compressed(io.OUT/'invariant.npz',x=torch.stack(results).cpu().numpy(),err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name(),ev=ev.cpu().numpy())
if __name__=='__main__':run()
