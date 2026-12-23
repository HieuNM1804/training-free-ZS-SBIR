"""Reproduce matched domain contrasts without storing or changing a retrieval index."""
from .role_readspread_report import d,p,np,sha,ci,matched


def read(name,mode):
    path = d/(name+'.npz')
    f = np.load(path)
    control = np.load(d/'role_displace_ind.npz')
    for key in ('ck','sk','ph','ev','fs','re','rad'):
        assert f[key]==control[key],key
    for key,src in [('code',name),('body','role_domainswap'),('rad','radial'),('re','role_reindex')]:
        assert f[key]==sha(p.with_name(src+'.py')),key
    r = np.load(d/'radial.npz')
    c = np.load(d/'content_measure.npz')
    u = np.load(d/'role_energyclamp.npz')
    old = np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
    native = np.load(d/'native_support.npz')
    assert c['sketch']==r['sketch']==u['sk']==f['sk']
    assert c['photo']==r['photo']==u['ph']==f['ph']
    assert u['code']==sha(p.with_name('role_energyclamp.py'))
    assert c['code']==sha(p.with_name('content_measure.py'))
    for arr in (r['src'],c['s'],native['s']):
        np.testing.assert_array_equal(f['src'],arr)
    for arr in (r['y'],c['y'],old['class_id'],f['g'][f['src']]):
        np.testing.assert_array_equal(f['y'],arr)
    np.testing.assert_array_equal(native['g'],f['g'])
    assert f['mode']==mode and f['err']<1.e-6 and f['errs'].max()<1.e-7
    official = r['a'][3,:,:2] if mode=='R' else old['ap_p'][:,:2]
    diff = np.abs(f['raw']-official)
    assert diff.shape==(14179,2) and len(f['g'])==17100
    print(mode,f['gpu'],sha(path),'err',f['err'],f['errs'].max())
    print('mAP P100',100*f['raw'].astype(float).mean(0),'max repeat error',diff.max())
    assert diff.max()<1.e-6
    a = f['scores']
    assert a.shape==(4,25,2) and np.isfinite(a).all()
    assert np.all((a[:,:,0]>=0)&(a[:,:,0]<=1+1.e-8))
    lin = (a[0]-a[1]-a[2]+a[3])[:,1]/2
    print('linear error',np.abs(lin-f['pred']).max())
    np.testing.assert_allclose(lin,f['pred'],rtol=0,atol=1.e-6)
    ids,inv,n = np.unique(f['src'],return_inverse=True,return_counts=True)
    assert len(ids)==2500 and (np.bincount(f['g'][ids])==100).all()
    assert f['paired'].shape==(2,14179)
    effects = []
    for i,key in enumerate(['SS','SP']):
        val = f['paired'][i]
        weighted = np.bincount(f['y'],weights=val/n[inv])/100
        np.testing.assert_allclose(weighted,a[i,:,0],atol=1.e-11,rtol=0)
        effects.append(np.stack(list(matched(u['rho'][:,None],c['s'],c['y'],val,
                                             (c['m']>1).sum(1))))[:,:,0])
    return a,np.stack(effects)


def show(label,a,gap):
    print(label)
    for j,metric in enumerate(('A','margin')):
        print(metric,'x100')
        ss,sp,ps,pp = 100*a[:,:,j]
        for k,x in [('SS',ss),('SP',sp),('PS',ps),('PP',pp),('SS-SP',ss-sp),
                    ('PP-PS',pp-ps),('interaction',(ss-sp+pp-ps)/2)]:
            ci(k,x)
    for j,subset in enumerate(('all','equal')):
        ss,sp = gap[:,j,:]
        ci(subset+' rho high-low SS',ss)
        ci(subset+' rho high-low SP',sp)
        ci(subset+' excess SP-SS',sp-ss)


def main():
    r,gr = read('role_domainswap','R')
    f,gf = read('role_domainswap_fixed','fixed')
    show('fixed',f,gf)
    show('R',r,gr)
    show('R - fixed',r-f,gr-gf)


if __name__=='__main__':
    main()
