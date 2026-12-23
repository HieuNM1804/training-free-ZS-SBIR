from .role_tailword_report import np,p,d,data,sha,summary


def report():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']]
    common=np.logical_and.reduce([data(k,True)[3]>=0 for k in 'BN'])
    for k in 'BN':
        tag='role_'+k.lower();a=np.load(d/(tag+'rankmap.npz'));f=np.load(d/(tag+'fixedrank.npz'))
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck'] and a['dev']==str(int(k=='N'))
        assert a['code']==sha(p.with_name('role_brankmap.py'))
        z=a['a'];assert z.shape==(4,14179,3) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[3,:,:2],r[k][:,:2]);g0,g1=f['g'][:,1:].T
        gt=g0>0;diff=(g1==1).astype(float)-(g0==1)
        change=np.bincount(g,weights=diff)/np.bincount(g)
        print(k,a['gpu'],z.mean(1)*100)
        for name,mask in [('all',np.ones(len(y),bool)),('covered',gt[r['s']]),('common',common[y])]:
            print(name,100*z[2:,mask].mean(1))
            for j,n in enumerate(('AP','P100','source')):summary(y[mask],n,(z[3]-z[2])[mask,j])
            if name!='all':
                summary(y[mask],'name',change[y[mask]])
                print('classes name down AP up',sum((change<0)&(np.bincount(y[mask],weights=(z[3]-z[2])[mask,0],minlength=25)>0)))
        summary(y,'interaction',(z[3]-z[2]-z[1]+z[0])[:,0])


if __name__=='__main__':report()
