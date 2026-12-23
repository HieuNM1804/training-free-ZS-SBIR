from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';path=d/f'role_{k}divisor.npz';a=np.load(path);v=np.load(d/f'role_{k}domainbeta.npz')
    assert a['code']==sha(p.with_name('role_bdivisor.py')) and a['ref']==sha(d/'native_support.npz')
    assert all(a[j]==v[j] for j in ['fileq','fileg','ev','dev','gpu','ck'])
    assert all(np.array_equal(a[h+i],v[h+j]) for i,j in [('00','10'),('11','11')])
    print(h,sha(path),float(a['errb']))
    def table(A,T,N,F):
        X=np.stack((A,T,N,F));assert X.shape==(4,len(y)) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
        print('00 10 01 11',np.round(100*X.mean(1),6))
        e=(T-A+F-N)/2;g=(N-A+F-T)/2;assert abs(e+g-F+A).max()<1.e-10
        for name,x in [('numerator',e),('divisor',g),('interaction',F-T-N+A)]:ci(name,x,np.zeros(len(y)))
    V=[a[h+i][:,0].astype(float) for i in ['00','10','01','11']];table(*V)
    if h!='B':
        A,N=a[h+'L0'].T;T,F=a[h+'L1'].T;table(A,T,N,F)
        ci('precision 00',A,V[0]);ci('precision 11',F,V[3])
if __name__=='__main__':
    for h in 'BWN':report(h)
