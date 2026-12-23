"""After ranking only: incompatible corrections to a single pair of photos."""
from .radial import io,torch,np,metric
from . import role_preference as rp,native_ties as nt,refine_measure as rm

def load(tag,c,T,mu,y,g):
    data=torch.empty(len(y),len(g));ap=[];n=0
    for v in rp.scores(tag,c,T,mu):
        s=v.cpu();a=slice(n,n+len(s));n+=len(s)
        ap.append(metric.evaluate.batched_metrics(s,y[a],g,0,100)[:,0])
        data[a]=((1+s)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1)
    assert n==len(y)
    assert all(batch.isfinite().all() for batch in data.split(256))
    print(tag,'raw AP',float(torch.cat(ap).double().mean()),flush=True)
    return data,torch.cat(ap).double()

def ranks(X,P,N):
    order=X.topk(len(P)+len(N),1,sorted=True).indices
    I=torch.empty_like(order).scatter_(1,order,torch.arange(1,order.size(1)+1).expand_as(order))
    a=I[:,P].cuda();b=I[:,N].cuda();r=a.sort(1).values.contiguous()
    return r,torch.searchsorted(r,b.contiguous()),a

def matrices(x,z,P,N,last):
    m=len(P);S=x[:,P].cuda();T=z[:,P].cuda()
    r0,k0,_=ranks(x,P,N);r1,k1,rank=ranks(z,P,N)
    j=torch.arange(1,m+1,device='cuda',dtype=torch.double)
    f=(j/(m*r0*r1)).cumsum(1);f=torch.nn.functional.pad(f,(1,0))
    w=f.gather(1,k1)-f.gather(1,k0)
    delta=(j/r1-j/r0).mean(1)
    torch.testing.assert_close(w.sum(1),delta,atol=1e-9,rtol=0)
    weight=(w.abs()/(k1-k0).abs().clamp_min(1)).float()
    if last:
        j1=rank.argsort(1).argsort(1)+1;lower=1./(m*(m+rank-j1).float())
    X=x.cuda();Z=z.cuda()
    for i in range(0,len(N),192):
        l=slice(i,i+192);A=S[:,:,None];B=T[:,:,None]
        C=X[:,N[l]][:,None,:];D=Z[:,N[l]][:,None,:]
        def dot(mask):return (mask*weight[:,None,l]).sum(0)
        out=[dot((A<C)&(B>D)),dot((A>C)&(B<D))]
        if last:out.append(((B<D)*lower[:,:,None]).sum(0))
        yield N[l],torch.stack(out),delta

def reduce(mat,groups,w):
    # Sum min(A a, B b) via the sorted ratio a/b for 5001 paired draws.
    dev=mat.device;u=torch.tensor(w,device=dev);q=len(w);M=int(w.max())+1
    grid=torch.arange(M,dtype=torch.double,device=dev);f=grid[None,:]/grid[:,None].clamp_min(1)
    out=torch.zeros(q,len(mat),device=dev,dtype=torch.double);total=[]
    for i,I in enumerate(groups):
        row=mat[:,I];total.append(row.sum((1,2),dtype=torch.double))
        for j,J in enumerate(groups[:i]):
            for k,(a,b) in enumerate(zip(row[:,:,J],mat[:,J[:,None],I[None,:]].transpose(1,2))):
                mask=(a>0)&(b>0);a=a[mask].double();b=b[mask].double()
                if not a.numel():continue
                x,it=torch.sort(a/b);t=torch.searchsorted(x,f);v=torch.nn.functional.pad(a[it].cumsum(0),(1,0));h=torch.nn.functional.pad(b[it].cumsum(0),(1,0))
                table=grid[:,None]*v[t]+grid[None,:]*(h[-1]-h[t]);table[0]=0
                torch.testing.assert_close(table[1,1],torch.minimum(a,b).sum(),atol=1e-8,rtol=1e-8)
                out[:,k]+=table[u[:,i],u[:,j]]
    return (u.double()@torch.stack(total)).cpu().numpy(),out.cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    groups=[(g==i).nonzero().flatten() for i in range(25)]
    w=np.vstack([np.ones(25,dtype=int),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    z,ap=load('z',c,T,mu,y,g);data={};means=[float(ap.mean())]
    for tag in ['R','W0','h']:
        x,a=load(tag,c,T,mu,y,g);means.append(float(a.mean()));last=tag=='h'
        mat=torch.zeros((2+int(last),len(g),len(g)),device='cuda')
        for i,P in enumerate(groups):
            N=(g!=i).nonzero().flatten();q=(y==i)
            for J,vals,delta in matrices(x[q],z[q],P,N,last):mat[:,P[:,None],J[None,:]]=vals
            torch.testing.assert_close(delta.cpu(),ap[q]-a[q],atol=5e-7,rtol=0)
        total,minor=reduce(mat,groups,w);del mat,x
        data[tag]=np.stack([total,minor]);print(tag,total[0],minor[0],flush=True)
    n=(w@np.bincount(y.numpy()))[:,None]
    stats=[];effects=[]
    for name in ['R','W0','h']:
        a,b=data[name];stats.extend([100*a/n,100*b/n,100*b/a.clip(min=1e-30)])
        effects.append(100*b[:,:2]/n)
    stats.extend([effects[0]-effects[2],effects[1]-effects[2]])
    M=np.hstack(stats);assert np.isfinite(M).all()
    np.savez_compressed(io.OUT/'role_biflip.npz',values=M[0],ci=np.quantile(M[1:],[.025,.975],axis=0),
        ap=means,worst=np.max(M,axis=0),code=io.sha(__file__),rp=io.sha(rp.__file__),rm=io.sha(rm.__file__),
        nt=io.sha(nt.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
