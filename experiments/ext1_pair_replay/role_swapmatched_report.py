"""Compare equally sized sets of source and near-mass substitutes, Ext-1."""
from .role_readspread_report import p,d,np,sha,W

def cases(k):
    r=np.load(d/'native_support.npz');s=r['s'];n=len(s);y=r['g'][s];assert n==14179
    a=np.load(d/f'role_{k.lower()}exchangemass.npz')
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_bexchangemass.py'))
    i,j=a['a'],a['b'];q=np.r_[i,j];o=np.r_[j,i];t=a[k];top=a[k+'top']
    assert (s[q]==s[o]).all() and np.array_equal(np.bincount(q,minlength=n),np.bincount(s)[s]-1)
    conf=np.roll(t[:,3],len(i));ix=np.flatnonzero(top[q]!=top[o]);ix=ix[np.argsort(-conf[ix],kind='stable')]
    key=q.astype(np.int64)*32875+top[o];_,pos=np.unique(key[ix],return_index=True)
    rows=ix[np.sort(pos)];assert (np.diff(conf[rows])<=0).all()
    assert len(np.unique(key[ix]))==len(rows)
    q=q[rows];t=t[rows];conf=conf[rows];f=t[:,4];c=t[:,5];mass=t[:,3]-f
    close=(abs(c-f)<.05*mass)
    def group(x):return np.unique(np.stack([q,x],1),axis=0,return_inverse=True,return_counts=True)[1:]
    gid,count=group(c);unique=count[gid.ravel()]==1
    actual=set(zip(q,f));separate=np.array([(u,w) not in actual for u,w in zip(q,c)])
    for mode,mask in [('all',np.ones(len(q),bool)),('close',close),('strict',close&unique&separate)]:
        sel=q[mask];gain=t[mask,1:3]-t[mask,:1];cnt=np.bincount(sel,minlength=n)
        yield mode,y,sel,gain,cnt,conf[mask],t[mask,3],f[mask]


def report():
    for k in 'BN':
        for mode,y,q,gain,count,conf,own,prob in cases(k):
            den=W@np.bincount(y);n=len(y);best=np.zeros((n,2));np.maximum.at(best,q,gain)
            rnd=np.zeros_like(best);np.add.at(rnd,q,gain/count[q,None]);chosen=np.zeros_like(best)
            u,ix=np.unique(q,return_index=True);chosen[u]=gain[ix]
            print(k,mode,'attempts recipients multiple',len(q),len(u),sum(count>1))
            for name,M in [('best',best),('random',rnd),('conf',chosen)]:
                print('plus minus',np.round(100*np.r_[M.clip(min=0).mean(0),M.clip(max=0).mean(0)],5))
                b=100*(W@np.bincount(y,weights=M[:,0]-M[:,1]))/den
                print(name,np.round(100*M.mean(0),5),'diff',np.round([b[0],*np.quantile(b[1:],[.025,.975])],5))

if __name__=='__main__':report()
