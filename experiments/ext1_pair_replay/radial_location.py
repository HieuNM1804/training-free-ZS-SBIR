"""Post-ranking attribution only. No changes to extraction or benchmark scores."""
from . import radial
from .radial import io,torch,np,extract,metric,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,s=io.labels();y=gl[s];g=gl.cuda();N=len(y)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((len(g),len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    G=freeze.source('photo')[0]['visual'].cuda();Q=freeze.source('sketch')[0]['visual']
    H=torch.nn.functional.one_hot(g,25).double();H/=H.sum(0)
    A=torch.empty((N,2,8));B=torch.empty((N,2,5));E=torch.empty((N,2))
    for l,_,q,sketch in extract('sketch',ij,scale,'R'):
        t=slice(l,l+len(q));c=y[t].cuda();pos=g[None]==c[:,None]
        def ap(x):return metric.evaluate.batched_metrics(x.cpu(),y[t],gl,0,100)[:,0]
        terms=[]
        for j,z in enumerate([Q[t].cuda()@G.T,q@bank.T]):
            E[t,j]=ap(z);f=z.double();f-=f.mean(1,keepdim=True);h=f@H;mu=h[:,g];w=f-mu
            r=w.square().mean(1).sqrt();d=f.square().mean(1).sqrt();good=h.gather(1,c[:,None]);h.scatter_(1,c[:,None],-torch.inf)
            gap=good[:,0]-h.max(1).values
            B[t,j]=torch.stack([gap,gap/r,gap/d,r,d],1).cpu()
            terms.append((torch.stack([mu,w*pos,w*~pos]),(r,d)))
        for k in range(2):
            a,b=[v/h[k][None,:,None] for v,h in terms]
            for m in range(8):
                score=sum((b if (m>>j)&1 else a)[j] for j in range(3))
                A[t,k,m]=ap((score/score.abs().amax(1,keepdim=True)).float())
        if l%2048==0:print(l,flush=True)
    assert A.isfinite().all() and B.isfinite().all()
    np.savez_compressed(io.OUT/'radial_location.npz',a=A.numpy(),b=B.numpy(),end=E.numpy(),y=y.numpy(),sketch=sketch,photo=photo,gpu=torch.cuda.get_device_name(),code=io.sha(__file__),base=io.sha(radial.__file__),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
