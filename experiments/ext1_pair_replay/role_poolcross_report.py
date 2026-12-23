from .role_tailword_report import np,p,d,sha,summary
from .role_b1spectrum_report import read


def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];s=r['s'];rows=[]
    ref=np.concatenate([read('role_b1spectrum'+('_w' if i else ''),i)[1] for i in (0,1)],1)
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'poolcross.npz'))
        assert a['code']==sha(p.with_name('role_bpoolcross.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'];assert z.shape==(2,14179,6) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[:,:,0],ref[3*j,::3]);rows.extend(z)
    np.testing.assert_array_equal(rows[0],np.load(d/'role_bpoolstage.npz')['a'][1]);np.testing.assert_array_equal(rows[3],np.load(d/'role_bsourcenull.npz')['a'][0])
    X=np.stack(rows);X[:,:,5]=X[:,:,2]-X[:,:,4];keys,inv,n=np.unique(s,return_inverse=True,return_counts=True)
    for mode in ('query','source'):
        if mode=='source':
            y=r['g'][keys];X=np.stack([np.column_stack([np.bincount(inv.ravel(),weights=h)/n for h in row.T]) for row in X])
        u,v,w,t=X;photo=(v-u+t-w)/2;sketch=(w-u+t-v)/2
        np.testing.assert_allclose(photo+sketch,t-u,rtol=0,atol=1e-12)
        print(mode,'AP P100 same drawn pool excess',np.round(100*X.mean(1),6))
        for title,vec in [('sketch',sketch),('photo',photo),('photo-sketch',photo-sketch),('joint',t-u),('interaction',t-v-w+u)]:
            for j,name in [(0,'AP'),(3,'99'),(5,'excess')]:summary(y,title+' '+name,vec[:,j])

if __name__=='__main__':report()
