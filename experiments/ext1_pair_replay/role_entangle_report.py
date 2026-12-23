from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];parts=[]
    for k in 'bn':
        a,b=[np.load(d/('role_'+k+u+'.npz')) for u in ('entangle','entwrite')]
        assert a['code']==sha(p.with_name('role_'+k+'entangle.py')) and a['dev']==str(int(k=='n'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'].astype(float);assert z.shape==(5,14179,2) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[[0,3]],b['a'][[5,4]])
        np.testing.assert_array_equal(a['scale'],b['scale'])
        np.testing.assert_allclose(a['ent'][[0,3]],a['ent'][[2,1]],atol=1e-5,rtol=0)
        assert a['err'].max()<1e-5
        print(k,a['gpu'],'err',a['err'].max(),'norm',np.quantile(a['norm'],[0,.25,.5,.75,1]))
        print('AP and P100',np.round(z.mean(1)*100,6))
        u,h,v,w,t=z[:,:,0];E=(h-u+w-v)/2;D=(v-u+w-h)/2
        np.testing.assert_allclose(E+D,w-u,atol=1.e-12)
        for title,x in [('gain',w-u),('entropy',E),('direction',D),('direction-entropy',D-E),('interaction',w+u-h-v),('unit',t-u),('gain-unit',w-t),('same entropy',v-u),('same direction',h-u)]:summary(y,title,x)

if __name__=='__main__':report()
