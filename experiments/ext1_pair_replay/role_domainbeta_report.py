"""Independent reconstruction of the two-domain factorial table."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';path=d/f'role_{k}domainbeta.npz';a=np.load(path);v=np.load(d/f'role_{k}affine.npz')
    assert a['code']==sha(p.with_name('role_bdomainbeta.py')) and a['ref']==sha(d/'native_support.npz')
    assert all(a[j]==v[j] for j in ['fileq','fileg','ev','dev','gpu','ck'])
    for i,j in [('00','2'),('11','4')]:assert np.array_equal(a[h+i],v[h+j])
    if h=='B':
        old=np.load(d/'role_blnshift.npz')
        assert np.array_equal(old['Bquery'],a['B01']) and np.array_equal(old['Bgallery'],a['B10'])
    X=np.stack([a[h+s] for s in ['00','10','01','11']]).astype(float)
    assert X.shape==(4,len(y),3) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
    print(h,sha(path),'AP P100 AUC',np.round(X.mean(1)*100,6))
    for index in [0,2]:
        A,Q,G,F=X[:,:,index];inter=F-Q-G+A
        effects=[Q-A,G-A,F-G,F-Q,inter,(Q-A+F-G)/2,(G-A+F-Q)/2]
        assert abs(effects[-2]+effects[-1]-(F-A)).max()<1e-10
        for name,eff in zip(['qfirst','gfirst','qlast','glast','interaction','qmean','gmean'],effects):ci(name+str(index),eff,np.zeros(len(y)))
if __name__=='__main__':
    for h in 'BWN':report(h)
