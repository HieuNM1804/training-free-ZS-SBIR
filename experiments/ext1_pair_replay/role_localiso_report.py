from .role_tailword_report import np,d,p,sha,summary


def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for k in 'BN':
        tag='role_'+k.lower()+'localiso';a=np.load(d/(tag+'.npz'))
        for key,file in [('code','role_blocaliso'),('caller',tag)]:assert a[key]==sha(p.with_name(file+'.py'))
        assert a['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['dev']==str(int(k=='N')) and a['ev']==r['ev']
        A=a['a'].astype(float);assert A.shape==(14179,4,2) and np.isfinite(A).all()
        np.testing.assert_array_equal(A[:,0],r[k][:,:2]);print(k,a['gpu'],np.round(100*A.mean(0),6))
        for j,label in [(1,'full'),(2,'local'),(3,'permuted')]:
            x=A[:,j,0]-A[:,0,0];summary(y,label,x);summary(y,label+' movement',a['z'][:,j]);summary(y,label+' positive',x.clip(min=0));summary(y,label+' negative',x.clip(max=0))
        summary(y,'local-control',A[:,2,0]-A[:,3,0]);summary(y,'oracle global or local',A[:,:3,0].max(1)-A[:,0,0])
        C=np.load(d/('role_'+k.lower()+'weakcls.npz'))['values'].astype(float);X=C[1]-C[0]
        O=np.load(d/('role_'+k.lower()+'tailword.npz'))['ap'][:,1:]
        for i,j in [(0,2),(2,10),(10,32),(0,32)]:
            w=X[:,:,i:j];x=O[:,i:j];b=np.diff(x,axis=1);win=(w[:,:,:-1]>w[:,:,1:]).astype(float)
            summary(y,str((i,j))+' vs rank',((win[0]-1)*b).mean(1));summary(y,'vs other',((win[0]-win[1])*b).mean(1))


if __name__=='__main__':report()
