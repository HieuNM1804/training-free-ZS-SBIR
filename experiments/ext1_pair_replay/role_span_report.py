"""Verify role-space decomposition and compare the four single-intervention rankings."""
from .role_readspread_report import d,p,np,sha,ci,W
from .role_contrast_report import effect


def read(name,idx):
    path = d/(name+'.npz')
    f = np.load(path)
    old = np.load(d/'role_contrast.npz')
    for k in ('src','g','nt','ec','rm','ck','cache','gpu','ref'):
        np.testing.assert_array_equal(f[k],old[k])
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_span.py')) and f['idx']==idx
    assert f['check'].max()<1.e-9 and f['err'].max()<1.e-6
    spec = f['spec']
    assert spec.shape==(512,) and spec.min()>33121*spec.max()*np.finfo('float64').eps
    np.testing.assert_allclose(f['totals'][1],f['totals'][2:].sum(),atol=1.e-11,rtol=1.e-10)
    trace = f['trace'].astype(float)
    assert trace.shape==((14179 if idx==0 else 17100),3)
    assert np.isfinite(trace).all() and trace.min()>=0 and trace[:,:2].max()<=1.00001
    a = f['sums']
    ap = f['ap'].astype(float)
    y = f['g'][f['src']]
    n = np.bincount(y)
    assert a.shape==(4,25,4) and ap.shape==(4,14179)
    assert (a>=0).all() and (a<=n[None,:,None]+1.e-6).all()
    np.testing.assert_allclose(a[:,:,0],np.stack([np.bincount(y,x) for x in ap]),atol=.0001,rtol=0)
    np.testing.assert_allclose(ap[3],old['ap'][3],rtol=0,atol=1.e-6)
    np.testing.assert_allclose(a[3]/n[:,None],old['sums'][3]/n[:,None],rtol=0,atol=1.e-6)
    print(name,sha(path),f['gpu'],f['check'].max(),f['err'].max())
    print('singular values condition',spec[0],spec[-1],spec[-1]/spec[0])
    print('N/change N/total norm(Hx)',trace.mean(0).round(7))
    print('norm quantiles',np.quantile(trace[:,2],[0,.1,.5,.9,1]).round(6),'above unit',int((trace[:,2]>1).sum()))
    print('sum ratios',(f['totals'][3]/f['totals'][[1,0]]).round(6))
    print('mAP P100 mAP200 P200 empty')
    for tag,totals,empty in zip(('Y','Y+G','Y+N','X'),a,f['empty']):
        print(tag,(100*totals.sum(0)/len(y)).round(6),int(empty.sum()))
    y0,g,h,x = a
    effect('matched X-Y',x-y0,n)
    effect('within mean',((x-h)+(g-y0))/2,n)
    effect('outside mean',((x-g)+(h-y0))/2,n)
    effect('within vs outside',g-h,n)
    effect('interaction',x+y0-g-h,n)
    ok = effect('X minus within',x-g,n)
    print('N effect at both depths',bool(ok))
    return a,ap,trace,n


def main():
    q,aq,u,n = read('role_span',0)
    g,ag,v,_ = read('role_span_photo',1)
    np.testing.assert_array_equal(aq[3],ag[3])
    effect('N at full: sketch-photo',q[3]-q[1]-g[3]+g[1],n)
    effect('matched effect: sketch-photo',q[3]-q[0]-g[3]+g[0],n)


if __name__=='__main__':
    main()
