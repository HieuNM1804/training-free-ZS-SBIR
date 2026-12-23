"""Degree-one radial moment and controls. All gallery items remain eligible."""
from .mass import io,freeze,torch,np,conditional,signed_root,normalize,metric
from . import mass

def radial(z):
    return conditional(z,z.norm(dim=2))

def extract(role,ij,scale,choices):
    v,o,op,meta=freeze.cached(role);op={k:t.double() for k,t in op.items()}
    for l in range(0,len(v),64):
        sl=slice(l,l+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
        Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
        for h in choices:
            if h=='R':
                T=radial(Z)
                if l==0:
                    t=torch.cat([Z*.25,Z*.75,Z*0],1)
                    torch.testing.assert_close(radial(t),T,rtol=1e-10,atol=1e-11)
                    torch.testing.assert_close(T[:1],radial(Z[:1]),rtol=1e-10,atol=1e-11)
                    torch.testing.assert_close(T,Z.mT@normalize(Z,dim=2),rtol=1e-10,atol=1e-11)
            elif h=='C':T=conditional(Z,A.mean(1))
            else:assert h=='G';T=Z.mT@Z
            yield l,h,normalize(signed_root(T[:,ij[0],ij[1]])*scale).float(),meta['sha256']

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    _,gl,src=io.labels();y=gl[src];N=len(gl);assert len(y)==14179 and N==17100
    a=torch.full((4,len(y),3),float('nan'));idx=torch.arange(N);has=torch.bincount(src,minlength=N)>0
    bank=torch.empty((N,len(scale)),dtype=torch.float32,device='cuda')
    for j,col in enumerate('GCR'):
        for l,_,z,photo in extract('photo',ij,scale,col):bank[l:l+len(z)]=z
        assert l+len(z)==N
        for l,row,q,sketch in extract('sketch',ij,scale,'CR' if j==2 else 'C'):
            s=(q@bank.T).cpu();sl=slice(l,l+len(s));out=a[j+(row=='R'),sl]
            out[:,:2]=metric.evaluate.batched_metrics(s,y[sl],gl,0,100)
            order=((s+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(N,1,sorted=True).indices
            rank=torch.empty_like(order).scatter_(1,order,idx.expand_as(order))
            own=rank.gather(1,src[sl,None].long())
            out[:,2]=((rank>own)&has&(gl==y[sl,None])).sum(1)/99
        print(j,a.mean(1),flush=True)
    assert a.isfinite().all()
    np.savez_compressed(io.OUT/'radial.npz',a=a.numpy(),y=y.numpy(),src=src.numpy(),code=io.sha(__file__),source=io.sha(mass.__file__),photo=photo,sketch=sketch,gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
