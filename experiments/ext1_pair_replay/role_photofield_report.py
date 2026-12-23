"""Contrast the same photo pairs by presence of their top name among rivals."""
from .role_photopairs_report import np,d,W,interval,load


def report():
    r=np.load(d/'native_support.npz');g=r['g']; y=g[r['s']];z=-r['Nge']
    data=[load(k) for k in 'BN']
    group=np.unique(np.column_stack([g]+[x[1][:,0] for x in data]),axis=0,return_inverse=True)[1].ravel()
    ix=np.lexsort((z,group));parts=np.split(ix,1+np.flatnonzero(np.diff(group[ix])))
    lo=np.concatenate([a[:len(a)//2] for a in parts]);hi=np.concatenate([a[::-1][:len(a)//2] for a in parts])
    ok=z[hi]>z[lo];hi,lo=hi[ok],lo[ok];gg=g[hi];assert len(hi)==7025
    other=np.arange(25)[:,None]!=gg
    for k,(q,u,_,_) in zip('BN',data):
        assert np.array_equal(u[hi,0],u[lo,0]);rng=np.random.default_rng(42)
        c=np.load(d/('role_'+k.lower()+'crosshub.npz'))[k+'_cost']*100/len(y)
        high,low=c[:,hi],c[:,lo];m=high-low
        def present(ids,lab):return np.stack([np.isin(u[hi,0],ids[lab==i]) for i in range(25)])&other
        a=present(q[:,0],y);b=present(q,y);v=present(u[:,0],g)
        assert (a<=b).all() and np.allclose(m[~other],0)
        for name,w in [('Q1',a),('Q2',b),('G1',v),('G1-noQ2',v&~b)]:
            null=np.zeros(5000)
            for j in range(25):
                ix=np.arange(25)!=j
                pair=w[ix][:,gg==j].astype(float)@m[ix][:,gg==j].T
                perm=rng.random((5000,24)).argsort(1)
                null+=pair[np.arange(24),perm].sum(1)
            print(k,name,'exposure',round(w.sum()/other.sum(),5),'null',round(null.mean(),5),'p+',round((1+sum(null>=(w*m).sum()))/5001,6))
            for label,mask in [('seen',w),('absent',other&~w)]:
                t=m*mask
                print(label,np.round([high[mask].sum(),low[mask].sum()],5),interval(25*W@np.bincount(gg,t.sum(0))),interval(25*W@t.sum(1)))


if __name__=='__main__':report()
