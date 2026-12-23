"""Independent AP reconstruction and paired class bootstrap."""
from .role_leader_report import d,p,sha,np,r,y,ci,W,den

def replay(hit,match):
    def ap(z):return np.mean(z.cumsum()[z]/(np.where(z)[0]+1))
    other=~match
    inside=hit.copy();inside[match]=np.sort(hit[match])[::-1]
    drop=hit[~(match&~hit)]
    free=np.r_[np.ones(sum(hit&match),bool),hit[other]]
    cost=np.sum(np.cumsum(other&~hit)[other&hit]/(np.where(other&hit)[0]+1))/hit.sum()
    return [ap(hit),cost,ap(inside),ap(drop),ap(free),match[hit].mean()]

def report(h):
    k='n' if h=='N' else 'b';ref=d/f'role_{k}leader.npz';a=np.load(ref)
    f=d/f'role_{k}agree.npz';b=np.load(f)
    assert b['ref']==sha(ref) and b['code']==sha(p.with_name('role_bagree.py'))
    assert all(a[key]==b[key] for key in ['dev','ck','ev','gpu'])
    x=b[h+'A'];assert x.shape==(len(y),6)
    audit=np.array([replay(*row) for row in b[h+'audit']]);err=abs(audit-x[::2048]).max()
    assert err<1.e-10 and abs(x[:,0]-a[h+'S'][0,:,0]).max()<1.e-6
    base,cost,within,neg,free,cov=x.T
    assert (cost<=1-base+1e-10).all() and (base<=np.minimum(within,neg)+1e-10).all()
    assert (np.maximum(within,neg)<=free+1e-10).all() and np.max(x)<=1.00000001
    print(h,sha(f),'direct',len(audit),'checks','coverage %.6f'%(100*cov.mean()))
    z=100*(W@np.bincount(y,weights=cost))/(W@np.bincount(y,weights=1-base))
    print('outside %.5f share %.5f [%.5f,%.5f]'%(100*cost.mean(),z[0],*np.quantile(z[1:],[.025,.975])))
    for name,item in zip(['within','negative','free'],[within,neg,free]):ci(name,item,base)
if __name__=='__main__':
    for h in 'BWN':report(h)
