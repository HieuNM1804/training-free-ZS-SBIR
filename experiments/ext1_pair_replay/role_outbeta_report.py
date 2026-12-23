from .role_leader_report import d,p,sha,np,r,y,ci,W

def report(h):
    k='n' if h=='N' else 'b';path=d/f'role_{k}outbeta.npz';a=np.load(path);v=np.load(d/f'role_{k}domainbeta.npz')
    assert a['code']==sha(p.with_name('role_boutbeta.py')) and a['ref']==sha(d/'native_support.npz')
    assert a['offset']==sha(d/f'role_{k}offset.npz') and all(a[j]==v[j] for j in ['fileq','fileg','ev','dev','gpu','ck'])
    for j in ['10','11']:
        x=a[h+j];assert x.shape==(len(y),5) and np.isfinite(x).all()
        assert abs(x[:,0]-v[h+j][:,0]).max()<1e-6 and (x[:,1]+x[:,0]<=1+1e-12).all()
    A,F=[a[h+j] for j in ['10','11']];assert np.array_equal(A[:,3:],F[:,3:])
    u=F[:,0]-A[:,0];out=A[:,1]-F[:,1];ok=A[:,3]>0
    print(h,sha(path),'empty',sum(~ok))
    ci('overall',F[:,0],A[:,0]);ci('outside gain',out,np.zeros(len(y)));ci('other gain',u-out,np.zeros(len(y)))
    print('outside-only means',100*A[ok,2].mean(),100*F[ok,2].mean())
    for q in [F[:,2]-A[:,2]]:
        z=W@np.bincount(y[ok],weights=q[ok])/(W@np.bincount(y[ok]))
        print('sub AP delta %.5f [%.5f,%.5f]'%(100*z[0],*np.quantile(100*z[1:],[.025,.975])))
    den=W@np.bincount(y,weights=u)
    if (den>0).all():
        z=W@np.bincount(y,weights=out)/den
        print('share %.5f [%.5f,%.5f]'%(100*z[0],*np.quantile(100*z[1:],[.025,.975])))
if __name__=='__main__':
    for h in 'BWN':report(h)
