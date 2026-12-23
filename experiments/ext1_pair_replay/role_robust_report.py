"""Evaluate sensitivity to class weights from immutable Ext-1 query APs."""
from pathlib import Path
from itertools import combinations
import numpy as np

D = Path(__file__).resolve().parents[2] / 'docs/results/ext1-pair-replay'
r = np.load(D/'native_support.npz')
b = np.load(D.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
a = np.load(D/'refine_audit.npz')
x = np.load(D/'role_rgb_api.npz')
y = r['g'][r['s']]
n = np.bincount(y)
np.testing.assert_array_equal(b['class_id'], y)
assert (len(y), len(r['g']),len(n)) == (14179,17100,25) and n.min()>0
assert x['ck']==r['ck'] and a['ev']==r['ev']
raw = dict(B1=r['B'], W0=r['W'], product=b['product'], h=a['root'], z=x['x'][1])
old = np.load(D.parent/'ext1-visual-error-audit/results/zero.npz')
vis = np.load(D/'radial.npz')
np.testing.assert_array_equal(y,old['class_id'])
np.testing.assert_array_equal(y,vis['y'])
np.testing.assert_array_equal(r['s'],vis['src'])
raw.update(U=np.load(D/'support_split.npz')['union'],fixed0=old['ap_p'],R=vis['a'][3],CC=vis['a'][1])
means = {}
for name, arr in raw.items():
    v = 100.0*arr[:,0].astype(float)
    assert v.shape==y.shape and np.isfinite(v).all() and v.min()>=0 and v.max()<100.0001
    means[name] = np.bincount(y,v)/n
    print('%-8s AP %.6f macro %.6f'%(name,v.mean(),means[name].mean()))
boot = np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
groups = np.array(list(combinations(range(25),5)))
assert groups.shape==(53130,5)
print('pair, query delta [class bootstrap], macro, median, #wins, #>=1.5, top3 share %, rest, #groups<=0 (%), #groups>=1.5 (%), worst 2x')
for u,w in [('z','B1'),('z','W0'),('z','product'),('z','h'),('h','product'),('R','fixed0'),('R','CC'),('z','U'),('U','product'),('CC','fixed0')]:
    c = means[u]-means[w]
    t = c*n
    lo,hi = np.quantile((boot@t)/(boot@n),[.025,.975])
    i = t.argsort()[-3:]
    share = t[i].clip(min=0).sum()/t.clip(min=0).sum()
    rest = (t.sum()-t[i].sum())/(n.sum()-n[i].sum())
    m = c[groups].mean(1)
    assert abs(m.mean()-c.mean())<1e-10
    if u=='R' and w=='fixed0':
        print('R-fixed0 groups at least 2',int((m>=2).sum()),'of',len(m),'%.5f%%'%(100*(m>=2).mean()))
    f = np.sort(c)
    worst = (2*f[:12].sum()+f[12])/25
    print('%s-%s %.5f [%.5f, %.5f] %.5f %.5f %d %d %.3f %.5f %d (%.3f) %d (%.3f) %.5f'%(
        u,w,t.sum()/n.sum(),lo,hi,c.mean(),np.median(c),(c>0).sum(),(c>=1.5).sum(),100*share,rest,
        (m<=0).sum(),100*(m<=0).mean(),(m>=1.5).sum(),100*(m>=1.5).mean(),worst))

print('class-weighted decomposition, population SD total, first, second, covariance share first %, second %')
for lhs,mid,rhs in [('z','U','product'),('z','h','product'),('R','CC','fixed0')]:
    a,b = means[lhs]-means[mid],means[mid]-means[rhs]
    c = means[lhs]-means[rhs]
    np.testing.assert_allclose(a+b,c,atol=1e-10)
    share = np.dot(a-a.mean(),c-c.mean())/(25*c.var())
    print(lhs,mid,rhs,'%.5f %.5f %.5f %.3f %.3f'%(c.std(),a.std(),b.std(),100*share,100*(1-share)))
print('min k for positive, min k for threshold, worst over 20, 22, 25 classes')
for lhs,rhs,threshold in [('z','product',1.5),('z','U',1.5),('z','h',1.5),('R','fixed0',2.),('R','CC',2.)]:
    w = np.sort(means[lhs]-means[rhs]).cumsum()/np.arange(1,26)
    def first(v): return int(np.argmax(v)+1) if v.any() else 'none'
    print(lhs,rhs,first(w>0),first(w>=threshold),'%.5f %.5f %.5f'%tuple(w[[19,21,24]]))
