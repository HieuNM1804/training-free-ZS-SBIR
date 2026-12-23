"""Full set oracle for the previously observed within-source name swaps."""
from .role_readspread_report import p,d,np,sha,W

def report():
    r=np.load(d/'native_support.npz');s=r['s'];n=len(s);y=r['g'][s];assert n==14179
    den=W@np.bincount(y)
    def stats(x):
        z=100*(W@np.bincount(y,weights=x))/den
        return np.round([z[0],*np.quantile(z[1:],[.025,.975])],5)
    for k in 'BN':
        stem='role_'+k.lower();a=np.load(d/(stem+'exchangemass.npz'))
        assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_bexchangemass.py'))
        i,j=a['a'],a['b'];q=np.r_[i,j];o=np.r_[j,i];t=a[k];top=a[k+'top']
        assert (s[q]==s[o]).all() and len(np.unique(q*n+o))==len(q)
        assert np.array_equal(np.bincount(q,minlength=n),np.bincount(s)[s]-1)
        base=r[k][:,0].astype(float);err=abs(base[q]-t[:,0]);base[q]=t[:,0]
        assert np.array_equal(base[q],t[:,0]);print(k,'base',stats(base),'diag abs diff mean max',err.mean(),err.max())
        more=np.roll(t[:,3],len(i))>t[:,3];diff=top[q]!=top[o]
        for tag,keep in [('both',diff),('confident',diff&more)]:
            gain=np.zeros(n);np.maximum.at(gain,q[keep],t[keep,1]-t[keep,0]);assert np.all(gain+base<=1+1e-7)
            print(tag,'covered improved',len(np.unique(q[keep])),sum(gain>0),'gain',stats(gain),'loss fraction',np.round(gain.sum()/(1-base).sum(),5))
            for u in np.unique(q[keep])[::59]:
                assert abs(max([0.,*(t[keep&(q==u),1]-base[u])])-gain[u])<1.e-10

if __name__=='__main__':report()
