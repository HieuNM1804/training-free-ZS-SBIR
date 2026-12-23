from .role_leader_report import d,p,sha,np,r,y,ci

def report():
    effects=[]
    for i,k in enumerate('bn'):
        path=d/f'role_{k}crossbeta.npz';a=np.load(path);v=np.load(d/'role_bdomainbeta.npz')
        assert a['code']==sha(p.with_name('role_bcrossbeta.py')) and a['ref']==sha(d/'native_support.npz')
        assert all(a[j]==v[j] for j in ['fileq','fileg','ev','gpu','ck']) and str(a['dev'])==str(i)
        old=np.load(d/('role_b1channel'+('_w' if i else '')+'.npz'))['ap']
        X=np.stack([a[j] for j in ['lin0','prob0','lin1','prob1']]).astype(float)
        assert X.shape==(4,len(y),3) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
        print(k,sha(path),'AP P100 AUC',np.round(100*X.mean(1),6))
        err=abs(X[2:,:,0]-old);print('channel max error',err.max())
        assert err.max()<1e-6
        for j in range(2):
            e=X[i+2*j,:,0]-v[('W' if i else 'B')+'1'+str(j)][:,0]
            print('vs separate batch',j,abs(e).max(),100*e.mean());assert abs(e.mean())<1e-6
        A,B,C,D=X
        for j in (0,2):
            ci('w-b off '+str(j),B[:,j],A[:,j]);ci('w-b on '+str(j),D[:,j],C[:,j]);ci('interaction '+str(j),D[:,j]-C[:,j],B[:,j]-A[:,j])
        effects.append(D-C-B+A)
    for j in (0,2):ci('three-way '+str(j),effects[1][:,j],effects[0][:,j])
if __name__=='__main__':report()
