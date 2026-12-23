"""Condition the comparison on the same receiving sketch."""
from .role_readspread_report import p,d,np,sha,W

def cases():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g']
    for k in 'BN':
        stem='role_'+k.lower();file=d/(stem+'exchangemass.npz');v=np.load(file);z=np.load(d/(stem+'signmap.npz'))
        e=np.load(d/(stem+'exchangevote.npz'));assert e['ref']==sha(file) and e['code']==sha(p.with_name('role_bexchangevote.py'))
        a,b=v['a'],v['b'];A,B=np.split(v[k],2);left=A[:,3]<B[:,3];assert (s[a]==s[b]).all()
        q=np.where(left,a,b);donor=np.where(left,b,a);t=np.where(left[:,None],A,B);x=e['data']
        assert np.array_equal(x[:,:3],t[:,3:]);first,second=z['idx'].T;assert np.array_equal(first,v[k+'top'])
        name=first[donor];close=(t[:,3]-t[:,4])*.05>abs(t[:,4]-t[:,5]);gap=np.log(t[:,3]/np.maximum(t[:,4],t[:,5]))
        for tol in [1e-4,1e-3]:
            keep=np.flatnonzero(close&(name!=second[q])&(gap>z['gap'][q]+tol))
            _,ix=np.unique(np.stack([q[keep],name[keep]],1),axis=0,return_index=True);u=keep[ix]
            sets=np.split(u,np.flatnonzero(np.diff(q[u]))+1)
            i,j=np.concatenate([h[np.array(np.triu_indices(len(h),1)).T] for h in sets if len(h)>1]).T
            assert (q[i]==q[j]).all() and (name[i]!=name[j]).all() and np.array_equal(t[i,0],t[j,0])
            assert (name[i]<name[j]).all()
            yield k,tol,s,g,q,t,x,name,i,j,len(keep)


def report():
    for k,tol,s,g,q,t,x,name,i,j,nkeep in cases():
        queries,idx,count=np.unique(q[i],return_inverse=True,return_counts=True);src,inv,n=np.unique(s[queries],return_inverse=True,return_counts=True)
        cls=g[src];den=W@np.bincount(cls,minlength=25);print(k,tol,'raw pairs queries sources classes',nkeep,len(i),len(queries),len(src),len(np.unique(cls)))
        def ci(nm,y):
            v=np.bincount(idx.ravel(),weights=y)/count
            means=np.bincount(inv.ravel(),weights=v)/n
            b=100*(W@np.bincount(cls,weights=means,minlength=25))/den
            print(nm,np.round(np.r_[b[0],np.quantile(b[1:],[.025,.975])],5))
        delta=t[i,1]-t[j,1]
        def preference(z):return .5*np.sign(z[i]-z[j])*delta
        h=preference(np.sign(x[:,4::2]).sum(1));m=preference(np.sign(x[:,5::2]).sum(1))
        l=preference(t[:,4]);opt=.5*abs(delta);rnd=(t[i,1]+t[j,1])/2
        ci('random vs original',rnd-t[i,0]);ci('attention vs random',h);ci('mlp vs random',m)
        ci('probability vs random',l);ci('oracle vs random',opt);ci('attention vs probability',h-l)
        ci('attention vs mlp',h-m)
        assert np.all(np.maximum.reduce([h,m,l])<=opt+1e-12)

if __name__=='__main__':report()
