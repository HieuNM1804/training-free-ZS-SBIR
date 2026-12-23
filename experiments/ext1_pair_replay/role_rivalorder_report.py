"""Validate 276 negative-class order reversals and their sketch-specific share."""
from .role_readspread_report import d,p,np,sha,W,ci
from .role_rivalshift_report import ratios


def read(suffix,mode):
    name = 'role_rivalorder'+suffix
    path = d/(name+'.npz')
    f = np.load(path)
    old = np.load(d/'role_rivalshift.npz')
    for key in ('ck','fs','re','rad','gpu','swap','src','g','seed'):
        np.testing.assert_array_equal(f[key],old[key])
    assert f['rs']==old['body'] and f['mode']==mode and f['err'].max()<1.e-8
    np.testing.assert_array_equal(f['splits'],old['splits'][1:])
    for k,module in [('code',name),('body','role_rivalorder'),('nt','native_ties'),('rm','refine_measure')]:
        assert f[k]==sha(p.with_name(module+'.py'))
    if mode in ('fixed','R'):
        np.testing.assert_array_equal(f['keys'],[old['sk'],old['ph']])
        ref = np.load(d/('role_rivalshift'+suffix+'.npz'))
        np.testing.assert_allclose(f['panel'],ref['panel'][:,1:],atol=1.e-10,rtol=0)
    else:
        ns = np.load(d/'native_support.npz')
        np.testing.assert_array_equal(f['keys'],[ns['cache'],ns['code']])
        np.testing.assert_array_equal(f['src'],ns['s'])
        np.testing.assert_array_equal(f['g'],ns['g'])
    a = f['stats']
    assert a.shape==(2,3,25,7) and np.isfinite(a).all()
    assert np.all((a[:,:2,:,4:]>=0)&(a[:,:2,:,4:]<=1))
    assert (a[:,:2,:,5:].sum(3)<=a[:,:2,:,4]+1.e-9).all()
    np.testing.assert_allclose(a[...,0],a[...,5]-a[...,6],atol=1.e-11,rtol=0)
    np.testing.assert_allclose(a[...,3],(100*a[...,2]-a[...,1])/99,atol=1.e-11,rtol=0)
    print(mode,sha(path),f['gpu'],'empty',f['empty'].tolist(),'err',f['err'].max())
    return a


def show(a):
    for i,row in enumerate(a):
        print('seed',42+i)
        for j,key in enumerate(('loss','negative-only','unit')):
            k,t,c,u,rate,same,rev = 100*row[j].T
            print(key,'K,T,C,rate,same,opposite',np.round([v.mean() for v in (k,t,c,rate,same,rev)],6))
            if (W@k).min()>0:
                print('class/source/sketch pct',ratios(row[j,:,:4])[:3,0].round(4))
            for label,x in [('K',k),('K-T',k-t),('K-2T',k-2*t)]:
                ci(label,x)
            if i==0 and j==0 and (W@k).min()>0:
                print('strict share intervals',ratios(row[j,:,:4])[:3].round(4))


def main():
    methods = [('','R'),('_fixed','fixed'),('_cls','CLS'),('_z','z')]
    allstats = {}
    for suffix,mode in methods:
        allstats[mode] = read(suffix,mode)
        show(allstats[mode])
    for i in (0,1):
        for key,ref in [('R','fixed'),('z','CLS')]:
            k,t = (100*(allstats[key]-allstats[ref])[i,0,:,:2]).T
            ci(key+'-'+ref+' delta K',k)
            ci(key+'-'+ref+' delta K-T',k-t)


if __name__=='__main__':
    main()
