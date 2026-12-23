from .role_tailword_report import np,p,d,data,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    common=np.logical_and.reduce([data(k,True)[3]>=0 for k in 'BN'])
    for k in 'BN':
        tag='role_'+k.lower();o=np.load(d/(tag+'termshift.npz'));v=np.load(d/(tag+'rankmap.npz'))
        assert o['code']==sha(p.with_name('role_btermshift.py')) and o['ev']==r['ev'] and o['ck']==r['ck']
        assert o['ref']==sha(d/'native_support.npz') and o['dev']==str(int(k=='N'))
        ids=data(k,True)[3];assert np.array_equal(ids,o['ids'])
        z=o['a'].astype(float);assert np.isfinite(z).all() and z.shape==(14179,6,2)
        np.testing.assert_array_equal(z[:,:2],v['a'][2:,:,:2].transpose(1,0,2))
        print(k,o['gpu'],'limits',o['limits'].min(),o['limits'].max())
        u,w,c,b,h,j=z[:,:,0].T
        parts=[(c-u+w-b)/2,(b-u+w-c)/2,(h-u+w-j)/2,(j-u+w-h)/2]
        np.testing.assert_allclose(parts[0]+parts[1],w-u)
        np.testing.assert_allclose(parts[2]+parts[3],w-u)
        for name,m in [('covered',ids[y]>=0),('common',common[y]),('all',np.ones(len(y),bool))]:
            print(name,len(y[m]),np.round(z[m,:,0].mean(0)*100,4))
            for lab,x in zip(['name','rest','positive','negative','total','name interaction','positive interaction'],[*parts,w-u,w-c-b+u,w-h-j+u]):
                if name!='all' or lab in ('positive','negative','total'):summary(y[m],lab,x[m])

if __name__=='__main__':report()
