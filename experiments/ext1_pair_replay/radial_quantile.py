"""Rank-only post hoc diagnostics on the two frozen endpoints."""
from . import radial
from .radial import io,torch,np,extract,metric,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,s=io.labels();y=gl[s];g=gl.cuda();N=len(y);n=len(g)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((n,len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    G=freeze.source('photo')[0]['visual'].cuda();Q=freeze.source('sketch')[0]['visual']
    H=torch.nn.functional.one_hot(g,25).double();H/=H.sum(0)
    A=torch.empty((N,2,8));E=torch.empty((N,2));idx=torch.arange(1,n+1,device='cuda').double()
    u=1-(idx-.5)/n;table=torch.stack((u,torch.special.ndtri(u)))
    for l,_,q,sketch in extract('sketch',ij,scale,'R'):
        t=slice(l,l+len(q));c=y[t].cuda();pos=g[None]==c[:,None];terms=[]
        def ap(order):
            hit=g[order]==c[:,None]
            return ((hit.cumsum(1)/idx)*hit).sum(1)/hit.sum(1)
        for j,z in enumerate([Q[t].cuda()@G.T,q@bank.T]):
            order=((z.cpu()+1.)*.5).clamp(min=torch.finfo(z.dtype).eps,max=1.).topk(n,1,sorted=True).indices.cuda()
            E[t,j]=ap(order).cpu()
            f=torch.empty((2,len(q),n),device='cuda',dtype=torch.double)
            f.scatter_(2,order[None].expand_as(f),table[:,None,:].expand_as(f))
            mu=(f@H)[:,:,g];w=f-mu
            terms.append(torch.stack([mu,w*pos,w*~pos]))
        a,b=terms
        for m in range(8):
            score=sum((b if (m>>j)&1 else a)[j] for j in range(3))
            for k in range(2):A[t,k,m]=ap(score[k].argsort(dim=1,descending=True,stable=True)).cpu()
        if l%2048==0:print(l,flush=True)
    assert A.isfinite().all() and torch.equal(A[:,:,[0,7]],E[:,None,:].expand(-1,2,-1))
    np.savez_compressed(io.OUT/'radial_quantile.npz',a=A.numpy(),end=E.numpy(),y=y.numpy(),sketch=sketch,photo=photo,gpu=torch.cuda.get_device_name(),code=io.sha(__file__),base=io.sha(radial.__file__),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
