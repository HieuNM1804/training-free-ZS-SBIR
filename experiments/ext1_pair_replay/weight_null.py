"""Single-image orthogonal complement of the checkpoint second moment."""
from . import radial,radial_axis
from .radial import io,torch,np,extract,normalize,metric

def project(x,v):
    return normalize(x-(x@v)[:,None]*v)

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    U=radial_axis.references(ij,scale);_,gl,src=io.labels();y=gl[src];N=len(gl)
    assert len(y)==14179 and N==17100
    bank=torch.empty((N,len(scale)),device='cuda');a=torch.full((4,len(y),3),float('nan'))
    ids=torch.arange(N);has=torch.bincount(src,minlength=N)>0;error=0.
    def encode(x,j):
        nonlocal error
        if j==0:return x
        v=U[j-1];z=project(x,v)
        error=max(error,float((z@v).abs().max()),float((z.norm(dim=1)-1).abs().max()))
        return z
    for j in [0,1,2]:
        for l,_,z,photo in extract('photo',ij,scale,'R'):
            bank[l:l+len(z)]=encode(z,j)
            if l==0 and j:torch.testing.assert_close(bank[:1],project(z[:1],U[j-1]),rtol=1e-5,atol=1e-6)
        for l,_,q,sketch in extract('sketch',ij,scale,'R'):
            for k in ([0,3] if j==0 else [j]):
                s=(encode(q,1 if k==3 else k)@bank.T).cpu();sl=slice(l,l+len(s));out=a[k,sl]
                out[:,:2]=metric.evaluate.batched_metrics(s,y[sl],gl,0,100)
                order=((s+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(N,1,sorted=True).indices
                rank=torch.empty_like(order).scatter_(1,order,ids.expand_as(order))
                own=rank.gather(1,src[sl,None].long())
                out[:,2]=((rank>own)&has&(gl==y[sl,None])).sum(1)/99
        print(j,a[j].double().mean(0),error,flush=True)
    assert a.isfinite().all() and error<2e-5
    np.savez_compressed(io.OUT/'weight_null.npz',a=a.numpy(),y=y.numpy(),s=src.numpy(),code=io.sha(__file__),base=io.sha(radial.__file__),axis=io.sha(radial_axis.__file__),photo=photo,sketch=sketch,err=error,gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
