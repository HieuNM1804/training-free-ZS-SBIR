"""Does excess sensitivity to one address predict the AP value of a name?"""
from .role_gaprun_report import np,p,d,sha,summary

def local(x):
    return x[:,1:-1]-(x[:,:-2]+x[:,2:])/2

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for k in 'bn':
        s='role_'+k;z=np.load(d/(s+'minstream.npz'));u=np.load(d/(s+'tailword.npz'))
        assert z['ref']==u['ref']==sha(d/'native_support.npz') and z['code']==sha(p.with_name('role_bminstream.py')) and u['code']==sha(p.with_name('role_btailword.py'))
        H=z['h'].astype(float);a=u['ap'][:,1:].astype(float);assert H.shape==a.shape==(14179,33)
        assert np.isfinite(H).all() and np.isfinite(a).all()
        S=np.sign(local(H));U=-local(a);n=len(y)
        print(k,'AP removal baseline mean abs drift pp',100*abs(u['ap'][:,0]-r[k.upper()][:,0]).mean())
        B=u['bounds'][:,1:,:];assert (B[:,:,0]<=a).all() and (a<=B[:,:,1]).all()
        for tag,j in [('all',slice(None)),('2-10',slice(9)),('11-32',slice(9,None))]:
            sign=S[:,j];value=U[:,j];pred=sign*value
            independent=(sign.sum(0)-sign)/(n-1)*value
            print(tag,'agreement',np.mean(pred>0),'ties',np.mean(pred==0))
            summary(y,'signed',pred.mean(1));summary(y,'minus cross-query', (pred-independent).mean(1));summary(y,'perfect-sign upper',abs(value).mean(1))
        # Post hoc, do unequal spacings explain the association? Bound the impact of AP precision too.
        L=u['logit'].astype(float);hi=L[:,:-2];lo=L[:,2:];mid=L[:,1:-1]
        assert (hi>=mid).all() and (mid>=lo).all()
        alpha=np.divide(mid-lo,hi-lo,out=np.full_like(mid,.5),where=hi>lo)
        def gap(x):return x[:,1:-1]-(alpha*x[:,:-2]+(1-alpha)*x[:,2:])
        np.testing.assert_allclose(gap(L),0,atol=1e-12)
        sign=np.sign(gap(H));value=-gap(a);c=sign-(sign.sum(0)-sign)/(n-1)
        lower=alpha*B[:,:-2,0]+(1-alpha)*B[:,2:,0]-B[:,1:-1,1]
        upper=alpha*B[:,:-2,1]+(1-alpha)*B[:,2:,1]-B[:,1:-1,0]
        assert (lower<=value+1.e-12).all() and (value<=upper+1.e-12).all()
        print('interp agreement',np.mean(sign*value>0))
        summary(y,'interpolated minus cross-query',(c*value).mean(1))
        summary(y,'interpolated lower',np.minimum(c*lower,c*upper).mean(1))
        summary(y,'interpolated upper',np.maximum(c*lower,c*upper).mean(1))
if __name__=='__main__':report()
