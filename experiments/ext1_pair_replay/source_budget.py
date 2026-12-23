"""Measure the sensitivity of class AP to fixing the source rank, with the rest frozen."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

def records(scores,src,g):
    # Exactly the same topk and score scaling as the evaluator.
    N=len(g)
    a=((scores+1)*.5).clamp(min=torch.finfo(scores.dtype).eps,max=1.)
    perm=a.topk(N,dim=1,sorted=True).indices
    hit=g[perm]==g[src,None]
    original=metric.evaluate.batched_metrics(scores,g[src],g,0,100)[:,0]
    m=hit.sum(1)
    rank=torch.arange(1,N+1,dtype=torch.double)
    def ap(h):
        return ((h.cumsum(1)/rank)*h).sum(1)/m
    ref=ap(hit)
    torch.testing.assert_close(ref,original.double(),atol=3.e-7,rtol=0)
    at=(perm==src[:,None]).long().argmax(1)
    assert hit.gather(1,at[:,None]).all()
    # Replay a single move explicitly on a second copy of the relevance string.
    h=torch.where(rank<=at[:,None]+1,hit.roll(1,1),hit);h[:,0]=True
    assert torch.equal(h.sum(1),m)
    direct=ap(h)-ref
    first=(~hit).long().argmax(1)
    h=torch.where(rank>first[:,None],hit.roll(-1,1),hit);h[:,-1]=False
    assert torch.equal(h.sum(1),m)
    direct_n=ap(h)-ref
    k=hit.cumsum(1);i=k.gather(1,at[:,None]).flatten()
    rows,col=hit.nonzero(as_tuple=True)
    pos=torch.zeros((len(scores),800),dtype=torch.int32)
    pos[rows,k[rows,col]-1]=(col+1).int()
    return pos,i,torch.stack([original,ref,direct,direct_n],1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    s=torch.from_numpy(r['s']).long();g=torch.from_numpy(r['g']).long()
    assert len(g)==17100 and g.bincount().max()==800
    store=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64)
        store.append(records((Q[sl]@G.T).cpu(),s[sl],g))
        if l%4096==0:print(l,flush=True)
    p,i,a=[torch.cat(u).cuda() for u in zip(*store)]
    m=(p>0).sum(1);valid=p>0
    assert torch.equal(m.cpu(),g.bincount()[g[s]])
    j=torch.arange(1,p.shape[1]+1,device=p.device,dtype=torch.double)
    t=p.double().clamp_min(1)
    ref=a[:,1]
    inc=((t-j)/(t*(t+1)))*valid
    gain=(1-j/t+inc.cumsum(1)-inc)*valid/m[:,None]
    real=gain.gather(1,i[:,None]-1).flatten()
    best=gain.gather(1,m[:,None]-1).flatten()
    torch.testing.assert_close(gain.max(1).values,best,atol=1e-13,rtol=0)
    torch.testing.assert_close(real,a[:,2],atol=1e-13,rtol=0)
    mean=gain.sum(1)/m
    def improvement(k,positive):
        if positive:
            b=torch.minimum(m,torch.full_like(m,k))
            return (b+(((j+b[:,None])/(t+b[:,None]))*(j<=(m-b)[:,None])).sum(1))/m-ref
        return ((j/torch.maximum(j,t-k))*valid).sum(1)/m-ref
    controls=[]
    for positive in [True,False]:
        one=improvement(1,positive)
        torch.testing.assert_close(one,best if positive else a[:,3],atol=1e-13,rtol=0)
        lo=0;hi=800 if positive else len(g)
        while lo+1<hi:
            mid=(lo+hi)//2
            if improvement(mid,positive).mean()>=.015:hi=mid
            else:lo=mid
        controls.append(torch.stack([torch.full_like(one,hi),improvement(lo,positive),improvement(hi,positive)],1))
    X=torch.cat([a,mean[:,None],best[:,None],*controls],1).cpu().numpy()
    print(X.mean(0),flush=True)
    np.savez_compressed(io.OUT/'source_budget.npz',x=X,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
