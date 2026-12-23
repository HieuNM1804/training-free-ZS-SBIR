from .role_tailword_report import np,d,p,sha,summary


def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];contrast=[]
    for name,k in [('b','W'),('n','N')]:
        o,v=[np.load(d/('role_'+name+s+'.npz')) for s in ['entdonor','readentropy']]
        assert o['code']==sha(p.with_name('role_bentdonor.py')) and o['dev']==str(int(k=='N'))
        assert o['ref']==v['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        z=o['a'].astype(float);assert np.isfinite(z).all() and z.shape==(4,14179,2)
        assert o['err'].max()<1e-5
        np.testing.assert_array_equal(z[0],v['a'][0]);index=o['perm'];h=o['H'];a=o['scale'].ravel()
        i=h.argsort(kind='stable');np.testing.assert_array_equal(index[i],i.reshape(-1,2)[:,::-1].ravel())
        assert (a>0).all() and len(a)==17100 and np.isfinite(a).all()
        print(k,'scale',np.round(np.quantile(a,[0,.25,.5,.75,1]),5),'geo',np.exp(np.log(a).mean()),'fraction sharper',(a>1).mean())
        print('near entropy gap',np.quantile(abs(h-h[index]),[.5,.99,1]),'mean log scale diff',np.mean(abs(np.log(a/a[index]))))
        print(k,o['gpu'],np.round(z.mean(1)*100,6));contrast.append(z[0,:,0]-z[1:,:,0])
    for sys,V in zip(('W','Z','Z-W'),[*contrast,contrast[1]-contrast[0]]):
        for label,x in zip(('vs random','vs common','vs near'),V):summary(y,sys+' '+label,x)

if __name__=='__main__':report()
