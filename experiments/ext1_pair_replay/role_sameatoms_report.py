from .role_leader_report import d,p,sha,np,r,y,ci

def report():
    for i,k in enumerate('bn'):
        path=d/f'role_{k}sameatoms.npz';a=np.load(path);v=np.load(d/f'role_{k}crossbeta.npz')
        assert a['code']==sha(p.with_name('role_bsameatoms.py')) and a['ref']==sha(d/'native_support.npz')
        assert all(a[j]==v[j] for j in ['fileq','fileg','ev','gpu','ck','dev']) and str(a['dev'])==str(i)
        assert all(np.array_equal(a[j],v[j]) for j in ['prob0','prob1'])
        X=np.stack([a[j] for j in ['lin0','prob0','lin1','prob1']]).astype(float)
        assert X.shape==(4,len(y),3) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
        print(k,sha(path),'AP P100 AUC',np.round(100*X.mean(1),6))
        A,B,C,D=X;E=v['lin0'].astype(float);F=v['lin1'].astype(float)
        for j in [0,2]:
            first=C-F-A+E;second=D-C-B+A;full=D-F-B+E
            assert abs(first+second-full).max()<1e-10
            for name,x in [('text',first),('softmax',second),('total',full),('base effect',C-F),('nonlinear',D-C)]:ci(name+str(j),x[:,j],np.zeros(len(y)))
if __name__=='__main__':report()
