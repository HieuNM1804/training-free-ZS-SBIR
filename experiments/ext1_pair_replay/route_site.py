"""Readout attribution using disjoint source halves. Ext-1 diagnostics only."""
import numpy as np, torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();ids=src.unique();cl=gl[ids].cuda()
    half=torch.as_tensor(np.load(io.OUT/'halves.npz')['half'][ids.numpy()],device='cuda')
    W=[];hashes=[];err=0.
    for part in [0,1]:
        match=torch.arange(25,device='cuda')[:,None]==cl
        a,b=[(k&(half==part)).double() for k in (match,~match)]
        W.append(a/a.sum(1,True)-b/b.sum(1,True))
    W=torch.cat(W);data=[]
    for role in ['sketch','photo']:
        V,old,op,log=freeze.cached(role);hashes.append(log['sha256']);xx=[]
        op={k:t.double() for k,t in op.items()}
        for j in range(0,len(V),128):
            sl=slice(j,j+128);a=old['attention'][sl].cuda().double()
            w=torch.stack([torch.ones_like(a)/49,a.mean(1,True).expand_as(a),a],1)
            t=(w.unsqueeze(-2)@V[sl].cuda().double()[:,None]).flatten(2)
            s=freeze.linear(t,op);err=max(err,(normalize(s[:,2])-old['visual'][sl].cuda()).abs().max().item())
            def features(x):
                u,m,h=x.unbind(1);z=torch.stack([u,m-u,h-m],1)/h.norm(dim=1)[:,None,None]
                return torch.cat([z,normalize(x,dim=2)],1).flatten(1)
            xx.append(torch.cat([features(t),features(s)],1))
        X=torch.cat(xx)
        if role=='sketch':
            col=torch.searchsorted(ids,src);assert torch.equal(ids[col],src)
            Q=W[:,col.cuda()]/src.bincount()[src].cuda();pool=Q@X
        else:pool=W@X[ids.cuda()]
        data.append([q.view(2,25,6,-1) for q in pool.split([4608,3072],1)])
    out=[]
    for q,p in zip(*data):
        def scale(t):return torch.cat([t[:,:,:3]/t[:,:,5:].norm(dim=-1,keepdim=True),normalize(t[:,:,3:],dim=3)],2)
        q,p=[torch.stack([t,scale(t)]) for t in (q,p)]
        A,B=torch.stack([(p+q)/2,(p-q)/2],1).unbind(2)
        C=A@B.transpose(-1,-2);out.append((C+C.transpose(-1,-2))/2)
    assert err<1e-5
    x=torch.stack(out).cpu().numpy()
    np.savez_compressed(io.OUT/'route_site.npz',x=x,err=err,cache=hashes,ref=io.sha(io.OUT/'amplify.npz'),code=io.sha(__file__))
    print(x.shape,err,x[:,:,:,:,5,5].mean(3))
if __name__=='__main__':run()
