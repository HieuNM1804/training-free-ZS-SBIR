"""Conditional confidence contrasts on saved Ext-1 ranks. No retrieval changes."""
from .role_sourceidentity_report import d,p,W,np,sha,load


def ledger(k):
    r=np.load(d/'native_support.npz'); _,ids,s,g=load(k)
    y=g[s]; n=np.bincount(y); m=np.bincount(g); tag='role_'+k.lower()
    assert len(y)==14179 and len(g)==17100
    a=np.load(d/(tag+'leader.npz'))
    l,c=[np.load(d/(tag+z+'.npz')) for z in ('lossfield','crosshub')]
    for obj,z in [(l,'lossfield'),(c,'crosshub')]:
        assert obj['base']==sha(d/'native_support.npz') and obj['ev']==r['ev']
        assert obj['code']==sha(p.with_name(tag+z+'.py')) and obj['dev']==str(int(k=='N'))
    loss=l['stats'][:,0]; pos=l['G'].copy(); pos[0]+=loss[g]
    neg=c[k+'_cost']; assert not np.any(neg[g,np.arange(len(g))])
    np.testing.assert_allclose(1-r[k][:,0],loss[y]+l['Q'][0],atol=1e-5)
    np.testing.assert_allclose(loss,neg.sum(1)/n,atol=1e-5)
    np.testing.assert_allclose(np.bincount(g,weights=pos[0])/m,loss,atol=1.e-10)
    u=n[g]/m[g]; values=np.column_stack((pos[0]*u,neg.sum(0),pos[1]*u,pos[2]*u))*100/len(s)
    np.testing.assert_allclose(values[:,:2].sum(0),100*(1-r[k][:,0].mean(dtype=float)),atol=1.e-4)
    assert (values>=0).all() and np.isfinite(values).all()
    return g,ids,a[k+'gap'],values


def interval(x):
    return np.round([x[0],*np.quantile(x[1:],[.025,.975])],5)


def pairs(g,ids,z,values,depth):
    # Form groups without encoding tuples in limited-width integer keys.
    key=np.column_stack((g,ids[:,:depth]))
    _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    order=np.lexsort((z,inv)); parts=np.split(order,np.flatnonzero(np.diff(inv[order]))+1)
    high=[];low=[]; ties=0; counts=np.zeros((25,3))
    for ix in parts:
        size=len(ix)//2
        if not size:continue
        i,j=ix[:size],ix[::-1][:size]; ok=z[i]<z[j]
        ties+=(~ok).sum(); high.extend(j[ok]);low.extend(i[ok])
        a,b=np.triu_indices(len(ix),1); m=z[ix[a]]<z[ix[b]]
        diff=values[ix[b[m]],:2]-values[ix[a[m]],:2]
        counts[g[ix[0]],0]+=len(diff)
        counts[g[ix[0]],1:]+=(np.sign(diff)*[-1,1]+1).sum(0)/2
    hi,lo=np.array(high),np.array(low)
    assert np.all(z[hi]>z[lo]) and np.array_equal(key[hi],key[lo])
    assert np.unique(np.r_[hi,lo]).size==2*len(hi)
    sel=values[hi]+values[lo]; delta=values[hi]-values[lo]
    def add(x):return np.bincount(g[hi],x,minlength=25)
    diff=np.stack([add(a) for a in delta.T],1)
    np.testing.assert_allclose(diff.sum(0),values[hi].sum(0)-values[lo].sum(0),atol=1e-9)
    print('depth',depth,'n/ties',len(hi),ties,'classes',len(np.unique(g[hi])),
          'covered %',np.round(100*sel[:,:2].sum(0)/values[:,:2].sum(0),3))
    for j in range(4):
        z0=25*W@diff[:,j]
        if j<2:
            win=(1+np.sign(delta[:,j])*[-1,1][j])/2
            print(['positive','negative'][j],interval(z0),'paired %',interval(100*(W@add(win))/(W@add(np.ones(len(win))))),
                  'all %',interval(100*(W@counts[:,1+j])/(W@counts[:,0])))
        else:print('pos half',j-1,interval(z0))


def report():
    for k in 'BN':
        g,ids,gap,values=ledger(k)
        print(k,'ledger',np.round(values.sum(0),6))
        for depth in [1,2,0]:pairs(g,ids,gap,values,depth)
        if k=='N':
            print('negative entropy')
            pairs(g,ids,-np.load(d/'native_support.npz')['Nge'],values,1)


if __name__=='__main__':report()
