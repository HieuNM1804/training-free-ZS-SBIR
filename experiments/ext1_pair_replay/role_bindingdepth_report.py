"""Matched, source-balanced depth profile. Each class contributes once per bootstrap draw."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'
W = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])/25


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def ci(key,x):
    assert x.shape==(25,)
    z = W@x
    print(key, '%.6f [%.6f,%.6f]'%(z[0], *np.quantile(z[1:],[.025,.975])), (x > 0).sum())


def main():
    path = d/'role_bindingdepth.npz'
    f = np.load(path)
    b = np.load(d/'role_writebind.npz')
    for key,name in [('code','role_bindingdepth'),('wb','role_writebind'),('nt','native_ties')]:
        assert f[key] == sha(p.with_name(name+'.py'))
    assert f['ref'] == sha(d/'native_support.npz') and f['ck'] == b['ck']
    assert f['counts'].tolist()==[14179,17100,2500]
    a, h = f['a'], f['heads']
    assert a.shape == (3,25,12,9) and h.shape == (3,12,12,9)
    np.testing.assert_allclose(a.mean(1),h.mean(2),atol=1.e-10)
    for z in (a,h,f['means']):
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z[...,1],z[...,2]+z[...,7],atol=1.e-10)
        np.testing.assert_allclose(z[...,2],z[...,3:7].sum(-1)-np.log(64),atol=1.e-10)
    for z in [f['raw'], f['rgb']]:
        np.testing.assert_allclose(z[...,3], z[...,:3].sum(-1),atol=1.e-10)
    np.testing.assert_allclose(f['means'][:,10][:,[0,8]], b['means'][:,:2], rtol=1.e-7, atol=1.e-9)
    print(f['gpu'],sha(path),f['counts'])
    print('C pos cross total: sketch, source, gallery',f['raw'].mean(1))
    print('unweighted sketch/photo MI at block 11',f['means'][:,10,0])
    print('MI layer, sketch, source, gallery, paired source-sketch, CI95, class+ head+')
    for l in range(12):
        dt = a[1,:,l,0]-a[0,:,l,0]
        print('%2d'% (l+1), *('%.6f'%v for v in a[:,:,l,0].mean(1)),
              '%.6f [%.6f,%.6f]'%(dt.mean(), *np.quantile(W[1:]@dt,[.025,.975])),
              (dt>0).sum(),(h[1,l,:,0]>h[0,l,:,0]).sum())
    print('layer | mean delta log I, log E, 2log vX, log vQ/vX, log vK/vX, log g, log I/E | abs E residual smaller classes')
    dif = a[1]-a[0]
    for l in range(12):
        v = dif[:,l,:]
        print('%2d'%(l+1),*('%+.5f'%x for x in v[:,1:8].mean(0)),
              (abs(v[:,2]-v[:,3])<abs(v[:,2])).sum())
    for key, group in [('sources',1),('gallery',2)]:
        x = (a[group]-a[0])[:,10]
        print(key, 'block 11')
        for j, label in enumerate(['MI','log MI','log E','2 log vX','log Q/X','log K/X','log g','log I/E','self mass']):
            ci(label, x[:,j])
        ci('spread minus half energy',x[:,3]-.5*x[:,2])
        ci('residual energy',x[:,2]-x[:,3])
        ci('absolute decrease',abs(x[:,2])-abs(x[:,2]-x[:,3]))
    r = f['raw'][1]-f['raw'][0]
    for j, key in enumerate(['conv','pos','cross','total']):
        ci('input '+key, r[:,j])


if __name__ == '__main__':
    main()
