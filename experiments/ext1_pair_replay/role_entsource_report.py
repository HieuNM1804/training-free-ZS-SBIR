from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];m=np.bincount(g)[y];n=np.bincount(g[np.unique(s)])[y]
    assert (n==100).all() and len(g)==17100 and len(s)==14179
    for k,token in [('b','W'),('n','N')]:
        a,b=[np.load(d/('role_'+k+u+'.npz')) for u in ('entsource','entfixed')]
        assert a['code']==sha(p.with_name('role_bentsource.py')) and a['dev']==str(int(k=='n'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'].astype(float);assert z.shape==(5,14179,5) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[:,:,:2],b['a']);np.testing.assert_array_equal(z[0,:,:2],r[token][:,:2])
        np.testing.assert_allclose(z[:,:,2]*(m-1),z[:,:,3]*(n-1)+z[:,:,4]*(m-n),atol=1e-10,rtol=0)
        if k=='n':np.testing.assert_array_equal(z[0,:,:3],np.load(d/'role_nrankmap.npz')['a'][3])
        print(token,a['gpu'],'AP P100 all drawn other',np.round(z.mean(1)*100,6))
        for j,label in [(1,'per-image'),(2,'common'),(3,'permuted'),(4,'norm')]:
            for l,label2 in [(0,'AP'),(2,'same'),(3,'drawn'),(4,'other')]:summary(y,label+' '+label2,z[j,:,l]-z[0,:,l])
        summary(y,'drawn minus chance',z[0,:,3]-.5)
        summary(y,'drawn minus other',z[0,:,3]-z[0,:,4])

if __name__=='__main__':report()
