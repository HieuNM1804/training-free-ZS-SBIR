"""Compare the direct pre-projection readout to its inverse reconstruction."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b'
    f=d/f'role_{k}directsvd.npz';v=np.load(f);a=np.load(d/f'role_{k}polar.npz');q=np.load(d/f'role_{k}project.npz')
    assert v['ref']==sha(d/'native_support.npz') and v['code']==sha(p.with_name('role_bdirectsvd.py'))
    assert all(np.array_equal(v[j],a[j]) for j in ['dev','ev','gpu','ck','sv']) and v['err']<1.e-10
    for key,n in [('q',14179),('g',17100)]:
        diff=v['diff'+key]
        assert v['file'+key]==q[key] and diff.shape==(n,) and np.isfinite(diff).all()
        print(h,key,'norm mean %.9g max %.9g'%(diff.mean(),diff.max()))
    print(sha(f))
    u=v[h+'11'].astype(float);w=a[h+'11'].astype(float)
    assert np.isfinite(u).all() and u.shape==w.shape==(len(y),2)
    print('abs delta AP max %.9g mean %.9g'%(abs(u-w)[:,0].max(),abs(u-w)[:,0].mean()))
    ci('AP direct',u[:,0],w[:,0]);ci('P100 direct',u[:,1],w[:,1])
if __name__=='__main__':
    for h in 'BWN':report(h)
