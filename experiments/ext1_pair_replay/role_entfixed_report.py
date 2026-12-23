from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for k,token in [('b','W'),('n','N')]:
        a,b,c=[np.load(d/('role_'+k+u+'.npz')) for u in ('entfixed','entwrite','entangle')]
        assert a['code']==sha(p.with_name('role_bentfixed.py')) and a['dev']==str(int(k=='n'))
        assert a['ref']==b['ref']==c['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'].astype(float);assert z.shape==(5,14179,2) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[[0,1]],b['a'][[5,4]])
        np.testing.assert_array_equal(z[[0,1]],c['a'][[0,3]])
        np.testing.assert_array_equal(a['scale'],b['scale']);np.testing.assert_array_equal(a['norm'],c['norm'])
        print(token,a['gpu'],'coefficient average',a['scale'][:,1].mean(),'norm',a['norm'].mean())
        print('AP and P100',np.round(z.mean(1)*100,6))
        for j,label in [(0,'original'),(2,'common'),(3,'permuted'),(4,'norm')]:
            summary(y,'per-image vs '+label,z[1,:,0]-z[j,:,0]);summary(y,'P100 vs '+label,z[1,:,1]-z[j,:,1])
        summary(y,'common vs norm',z[2,:,0]-z[4,:,0])
if __name__=='__main__':report()
