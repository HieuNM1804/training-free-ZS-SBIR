"""Compare two identity swaps below the second rank on the same query."""
from .role_readspread_report import p,d,np,sha,W

def report():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g']
    for k in 'BN':
        stem='role_'+k.lower();v=np.load(d/(stem+'exchangemass.npz'));z=np.load(d/(stem+'signmap.npz'))
        for f,name in [(v,'role_bexchangemass'),(z,'role_bsignmap')]:
            assert f['code']==sha(p.with_name(name+'.py')) and f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck']
        a,b=v['a'],v['b'];A,B=np.split(v[k],2);left=A[:,3]<B[:,3];src=s[a]
        assert (src==s[b]).all() and (A[:,3]!=B[:,3]).all()
        q=np.where(left,a,b);donor=np.where(left,b,a);t=np.where(left[:,None],A,B)
        mass=t[:,3]-t[:,4];rel=abs(t[:,4]-t[:,5])/np.where(mass>0,mass,1);close=(mass>0)&(rel<.05)
        first,second=z['idx'].T;assert np.array_equal(first,v[k+'top'])
        g2=z['gap'][q];gt=np.log(t[:,3]/t[:,4]);gc=np.log(t[:,3]/t[:,5]);same=first[donor]==second[q]
        print(k,'same check',same.sum(),np.max(abs(g2[same]-gt[same])),np.min(gt-g2,where=mass>0,initial=1))
        assert np.max(abs(g2[same]-gt[same]))<1e-4
        for tol in [1e-4,1e-3]:
            keep=close&~same&(gt>g2+tol)&(gc>g2+tol);count=np.bincount(src,weights=keep,minlength=len(g));ok=count>0
            n=np.bincount(g[ok],minlength=25);print(tol,'pairs sources classes',sum(keep),sum(ok),sum(n>0))
            for nm,x in [('real',(t[:,1]-t[:,0])*.5),('control',(t[:,2]-t[:,0])*.5),('real-ctrl',(t[:,1]-t[:,2])*.5),('rel',rel)]:
                m=np.bincount(src,weights=keep*x,minlength=len(g))[ok]/count[ok]
                val=np.bincount(g[ok],weights=m,minlength=25);ci=100*(W@val)/(W@n)
                print(nm,np.round(np.r_[ci[0],np.quantile(ci[1:],[.025,.975])],5),sum(val>0))

if __name__=='__main__':report()
