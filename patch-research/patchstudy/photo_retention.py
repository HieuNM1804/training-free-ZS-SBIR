"""Transport the fraction of each FP name surviving any single-edge removal onto P376."""
from pair_language import *
from bilateral_bank import pixels
from pathlib import Path

KEYS=('p376','retain','fp_words','common','shuffle','order')


def dist(z):
    return z/z.sum(1,keepdim=True)


def bank(h,B,minus,T):
    original=post(h.double(),T)
    common=((90*minus.double())@T.T).softmax(2).amin(1).minimum(original)
    r=common/original
    assert r.min()>0 and r.max()<=1.
    b=post(B.double(),T)
    retain=dist(b*r)
    pi=t.randperm(len(T),generator=t.Generator().manual_seed(42)).to(T.device)
    idx=retain.argsort(dim=1,descending=True,stable=True)
    order=t.empty_like(b).scatter_(1,idx,b.sort(dim=1,descending=True).values)
    return dict(p376=b,retain=retain,fp_words=original,common=dist(common),shuffle=dist(b*r[:,pi]),
                order=order),common.sum(1)


def scores(f,Q,h,photo,T):
    q=post(Q.double(),T)
    return dict(fp=f@h.T,**{k:q@p.T for k,p in photo.items()})


def shot_bank(m,files,ix,T):
    h,B=views(m,files,ix,False)
    other,_,minus,_=pixels(m,files,ix)
    assert (h-other).abs().max()<2.e-5
    v,_=bank(h,B,minus,T)
    return h,v


def replay_pixels(j,m,s,T,n=8):
    _,g,_,q,_=paths('sketchy_'+j)
    def calc(a,b):
        f,Q,_=views(m,q,a,True)
        h,P=shot_bank(m,g,b,T)
        r=scores(f,Q,h,P,T)
        return t.stack([r[k].double() for k in s],1)
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([v[iq].double() for v in s.values()],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    single=t.stack([calc([u],[v])[0,:,0] for u,v in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errs=[single-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
           b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
           b-e[n:],b-e[:n].flip(0)]
    err=t.stack([a.abs().amax(0) if a.ndim==2 else a.abs().amax((0,2)) for a in errs]).amax(0)
    print(j,'pixels',dict(zip(s,err.tolist())),flush=True)
    assert float(err.max())<2.e-4
    return dict(max_abs=dict(zip(s,err.tolist())),pairs=n,tol=2.e-4,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def load(j):
    f,h,Q,B,T,_,sha=features(j)
    old=earlier(j,sha,'error_triad')
    enc=earlier(j,sha,'bilateral_encode')
    name='bilateral'+j+'.npz'
    sha[name]=verified((name,'bilateral_encode'))
    assert sha[name]==enc['sha'] and enc['inputs']['photo'+j+'.npy']==sha['photo'+j+'.npy']
    with np.load(name) as data:minus=t.tensor(data['h'],device=f.device)
    return f,h,Q,B,T.double(),minus,sha,old


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,minus,sha,old=load(j)
    q=t.cat([post(v.double(),T) for v in Q.split(384)])
    s={k:t.empty(len(f),len(h),device='cuda',dtype=t.double) for k in KEYS}
    mass=[]
    # Form independent banks in tiles and batch the double products for throughput.
    for i in range(0,len(h),768):
        xs=[]
        for a in range(i,min(i+768,len(h)),48):
            ix=slice(a,a+48)
            vals,c=bank(h[ix],B[ix],minus[ix],T)
            xs.append(vals)
            mass.append(c)
        for k in KEYS:
            s[k][:,i:i+768]=q@t.cat([v[k] for v in xs]).T
        if i%3072==0:
            t.cuda.synchronize()
            print(j,i,round(time.monotonic()-start,1),flush=True)
    s=dict(fp=f@h.T,**s)
    assert all(t.isfinite(z).all() for z in s.values())
    del q,minus,xs
    ck=replay_pixels(j,m,s,T)
    remain=t.cat(mass)
    summarize('photo_retention',j,sha,ck,old,s,'retain',start,
              common_mass=[float(v) for v in [remain.min(),remain.mean(),remain.max()]])


if __name__=='__main__':main(run)
