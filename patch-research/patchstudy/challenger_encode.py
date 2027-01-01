"""Exact survivor integral for a word which can win once or must win twice."""
from direct_core import features,post,init,save,t,np
from core_competition import core,Path,hashlib
from functools import lru_cache
from itertools import permutations
import time


@lru_cache(None)
def quadrature(n,device):
    x,w=np.polynomial.legendre.leggauss(n)
    return tuple(t.tensor(y,device=device,dtype=t.float64)[None,:,None] for y in ((x+1)/2,w/2))


def race(p,mask,n=48):
    # An event on a core coordinate always stops, an outside word needs a second arrival.
    c=p[:,mask]
    d=p[:,~mask]
    b=c.sum(1,keepdim=True)
    rate=(b.square()+d.square().sum(1,keepdim=True)).sqrt()
    end=40/rate
    nodes,weights=quadrature(n,p.device)
    tt=end[:,None]*nodes
    # Use -bt + sum(log(1+pt)-pt) to avoid cancellation for nearly uniform rows.
    z=tt*d[:,None,:]
    survival=((z.log1p()-z).sum(2,keepdim=True)-b[:,None]*tt).exp()
    w=survival*weights*end[:,None]
    M=w.sum(1)
    ans=t.empty_like(p)
    ans[:,mask]=c*M
    ans[:,~mask]=d*(w*z/(1+z)).sum(1)
    at=end*d
    last=((at.log1p()-at).sum(1,keepdim=True)-b*end).exp()
    return ans,t.cat([M,end,last],1)


def enumerate_tiny():
    p=t.tensor([[.03,.1,.27,.08,.23,.29],[.3,.1,.1,.1,.2,.2]],device='cuda',dtype=t.float64)
    results=[]
    for size in [0,2,5,6]:
        mask=t.arange(6,device=p.device)<size
        expect=t.zeros_like(p)
        for n in range(7-size):
            for seq in permutations(range(size,6),n):
                mass=p[:,list(seq)].prod(1)
                for i in (*range(size),*seq):
                    expect[:,i]+=mass*p[:,i]
        val,m=race(p,mask)
        results.append(float((expect-val).abs().max()))
    assert max(results)<1e-9,results
    return results


def masks(device):
    _,c=core(device)
    rng=np.random.default_rng(42)
    return dict(test=c,reverse=~c,random=t.tensor(rng.permutation(c.cpu().numpy()),device=device),
                both=t.zeros_like(c))


@t.inference_mode()
def run(j):
    _,_,_,B,T,_,hashes=features(j)
    d=T.double()
    timing=time.monotonic()
    errors={}
    results={}
    for k,mask in masks(T.device).items():
        check=[]
        cache=[]
        stats=[]
        for i in range(0,len(B),48):
            p=post(B[i:i+48].double(),d)
            z,m=race(p,mask)
            check.append(t.stack([(z.sum(1)-1).abs().max(),m[:,2].max(),z.min()]))
            if i==0:
                oracle,_=race(p[:21],mask,96)
                refine=float((z[:21]-oracle).abs().sum(1).max())
                solo,_=race(p[:1],mask)
                alone=float((z[:1]-solo).abs().max())
                print('precision',j,k,refine,alone,check[0].tolist())
                assert max(refine,alone)<1e-8
            cache.append(z)
            stats.append(t.cat([m[:,:1],z[:,~mask].sum(1,keepdim=True)],1))
        raw=t.cat(cache)
        err=t.stack(check)
        mass,tail,minimum=float(err[:,0].max()),float(err[:,1].max()),float(err[:,2].min())
        assert mass<1e-8 and tail<1e-11 and minimum>=0,(mass,tail,minimum)
        file=Path('challenger_'+k+j+'.npy')
        assert not file.exists()
        with file.open('wb') as w:
            np.save(w,raw.cpu().numpy())
        with file.open('rb') as r:sha=hashlib.file_digest(r,'sha256').hexdigest()
        detail=np.quantile(t.cat(stats).cpu().numpy(),[.05,.25,.5,.75,.95],axis=0).T.tolist()
        errors[k]=dict(mass=mass,last=tail,minimum=minimum,refine=refine,alone=alone)
        results[k]=dict(sha=sha,quantiles=detail)
        print(j,k,sha,detail,time.monotonic()-timing)
        del raw,cache
    save('challenger_encode',j,dict(inputs=hashes,device=t.cuda.get_device_name(),
        peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-timing,
        errors=errors,results=results,tiny=enumerate_tiny()))


if __name__=='__main__':
    init()
    print('tiny',enumerate_tiny())
    for j in '12':run(j)
    print('DONE')
