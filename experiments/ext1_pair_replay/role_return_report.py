"""Paired return concentrations, local effects and independent AP checks."""
from .role_readspread_report import d,p,np,sha,W,ci,matched


def interval(v):
    z = W@v
    return z[0],*np.quantile(z[1:],[.025,.975])


def verdict(a):
    x = a[:2,:,1:].mean(2)
    contact = [interval(m[:,0]-m[:,1])[1]>0 for m in x]
    lo,hi = interval(x[1,:,4]-x[0,:,4])[1:]
    return any(contact) and (lo>0 or hi<0)


def main():
    path = d/'role_return.npz'
    f = np.load(path)
    for key,name in [('code','role_return'),('bd','role_bindingdepth'),('wb','role_writebind'),('nt','native_ties')]:
        assert f[key]==sha(p.with_name(name+'.py'))
    native = np.load(d/'native_support.npz')
    assert f['ref']==sha(d/'native_support.npz') and f['cache']==native['cache']
    assert f['ck']==native['ck'] and f['gpu']=='Tesla T4'
    for k,x in [('s','src'),('g','g')]:
        np.testing.assert_array_equal(native[k],f[x])
    a = f['a']
    assert a.shape==(3,25,11,6) and a.min()>=0 and np.isfinite(a).all()
    assert f['err'][:,[0,2]].max()<1.e-4 and f['means'].shape==(2,11,6)
    np.testing.assert_allclose(f['x'].mean(),f['means'][0,1:,4].mean(),atol=1.e-10)
    np.testing.assert_allclose(f['end'].mean(),f['means'][0,-1,4],atol=1.e-10)
    print(f['gpu'],sha(path),'errors',f['err'])
    print('pairs 1 to 11: H H0 write read projected raw')
    for name,x in zip(['sketch','photo source','gallery'],a):
        print(name,x[:,1:].mean((0,1)).round(7))
        if name!='gallery':
            print(x.mean(0).round(7))
    for key,select in [('all',slice(1,None)),('last',slice(-1,None)),('constant',slice(0,1))]:
        s,g = a[:2,:,select].mean(2)
        print(key)
        for label,v in [('sketch H-H0',s[:,0]-s[:,1]),('photo H-H0',g[:,0]-g[:,1]),
                        ('photo minus sketch excess',g[:,0]-g[:,1]-s[:,0]+s[:,1]),
                        ('photo minus sketch change',g[:,4]-s[:,4]),
                        ('photo minus sketch raw',g[:,5]-s[:,5])]:
            ci(label,v)
    print('mechanism gate',bool(verdict(a)))
    r = np.load(d/'radial.npz')
    c = np.load(d/'content_measure.npz')
    z = np.load(d/'refine_measure.npz')['x'][:,0]
    np.testing.assert_array_equal(f['src'],r['src'])
    np.testing.assert_array_equal(c['s'],r['src'])
    np.testing.assert_array_equal(c['y'],f['g'][f['src']])
    x = np.stack([f['x'],f['end']],1)
    for label,ap in [('z',z),('R',r['a'][3,:,0])]:
        for group in matched(x,c['s'],c['y'],ap.astype(float),(c['m']>1).sum(1)):
            ci(label+' AP high-low mean',group[:,0])
            ci(label+' AP high-low last',group[:,1])


if __name__=='__main__':
    main()
