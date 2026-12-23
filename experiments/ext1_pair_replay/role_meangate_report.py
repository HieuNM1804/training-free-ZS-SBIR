"""Paired comparison on fixed text rows, no other photo used for centering."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report():
    for i,k in enumerate('bn'):
        path=d/f'role_{k}meangate.npz';a=np.load(path);v=np.load(d/f'role_{k}sameatoms.npz')
        assert a['code']==sha(p.with_name('role_bmeangate.py')) and a['ref']==sha(d/'native_support.npz')
        assert all(a[j]==v[j] for j in ['fileq','fileg','ev','gpu','ck','dev']) and str(a['dev'])==str(i)
        print(k,sha(path));remainder=[]
        for z in '01':
            assert float(a['invariant'+z])<1e-12
            assert all(np.array_equal(a[j+z],v[j+z]) for j in ['lin','prob'])
            X=np.stack([a[j+z] for j in ['lin','cen','prob']]).astype(float)
            assert X.shape==(3,len(y),3) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
            print('beta',z,'AP P100 AUC',np.round(100*X.mean(1),6))
            A,B,C=X;remainder.append(C-B)
            for j in [0,2]:
                ci('center '+str(j),B[:,j],A[:,j]);ci('softmax '+str(j),C[:,j],B[:,j]);ci('difference '+str(j),B[:,j]-A[:,j],C[:,j]-B[:,j])
        for j in [0,2]:ci('interaction '+str(j),remainder[1][:,j],remainder[0][:,j])
if __name__=='__main__':report()
