"""Repeated drawings. Keep all observations in the gallery and use paired sources for the diagnostic only."""
import numpy as np,torch
from . import spatial as sp
from .head_pairs import io

@torch.inference_mode()
def run():
    io.setup();_,g,s=io.labels();ids,inv,count=s.unique(return_inverse=True,return_counts=True)
    q,photo=sp.features('sketch'),sp.features('photo');use=count>1
    y=g[ids[use]];n=count[use].double().cuda();k=torch.arange(25)[:,None]==y
    L=k.double().cuda();N=L.sum(1);L=L/N[:,None];print(use.sum(),N)
    def decompose(Q,P):
        z=Q.new_zeros(len(ids),Q.shape[1]).index_add_(0,inv.cuda(),Q)[use]
        norms=Q.new_zeros(len(ids)).index_add_(0,inv.cuda(),Q.square().sum(1))[use]
        selfss=(z.square().sum(1)-norms)/(n*(n-1));m=z/n[:,None];p=P[ids[use].cuda()]
        def blocks(a,b,same):
            M=(L@a)@(L@b).T
            within=(N*M.diag()-L@(a*b).sum(1))/(N-1)
            return torch.cat([(L@same)[:,None],within[:,None],M],1)
        return torch.stack([blocks(m,m,selfss),blocks(m,p,(m*p).sum(1)),blocks(p,p,p.square().sum(1))])
    def vec(x):return [x[0].double()]+[z.flatten(1).double() for z in x[1].unbind(1)]
    T=torch.stack([decompose(a,b) for a,b in zip(vec(q),vec(photo))]);print(T[:,:,:,:2].mean(2))
    np.savez_compressed(io.OUT/'replicate.npz',x=T.cpu().numpy(),counts=N.cpu().numpy(),cache=[q[-1],photo[-1]],code=io.sha(__file__),sp=io.sha(sp.__file__),ref=io.sha(io.OUT/'spatial.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
