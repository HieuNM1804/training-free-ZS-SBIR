"""Check Ext-1 full-depth recovery and compare paired gains at two depths."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_metricshift.npz');r=np.load(d/'native_support.npz')
assert sha(d/'role_metricshift-plan.md')=='48cee7f94ce6505c04f95797eaa3964abbb117024028d075bfb906b8eb139445'
for k,t in [('code','role_metricshift'),('rm','refine_measure'),('pv','paired_rivals')]:assert f[k]==sha(p.with_name(t+'.py'))
assert f['ev']==r['ev'] and f['ref']==sha(d/'native_support.npz') and f['err'].max()<1e-6
n=f['n'];y=r['g'][r['s']];np.testing.assert_array_equal(n,np.bincount(y))
A=f['sums']*100
assert A.shape==(6,25,4) and (A>=0).all() and (A<=100*n[None,:,None]+.01).all()
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(b['class_id'],y)
refs=[r['B'],r['W'],b['product'],np.load(d/'support_split.npz')['union'],np.load(d/'refine_audit.npz')['root'],np.load(d/'role_rgb_api.npz')['x'][1]]
assert list(f['tags'])==['B1','W0','product','U','h','z']
print(f['gpu'],sha(d/'role_metricshift.npz'),f['err'].max())
print('mAP P100 mAP200 P200 old mAP and maximum class AP deviation')
for k,a,ref in zip(f['tags'],A,refs):
    t=100*np.bincount(y,ref[:,0]);v=np.abs(a[:,0]-t)/n
    print(k,' '.join('%.6f'%x for x in [*a.sum(0)/n.sum(),t.sum()/n.sum(),v.max()]))
    assert abs(a[:,0].sum()-t.sum())/n.sum()<.005 and v.max()<.05
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('z vs baseline. all, 200, 200 minus all, class counts strictly positive')
for k,a in zip(f['tags'][:-1],A[:-1]):
    t=(A[-1]-a)[:,[0,2]];u=np.c_[t,t[:,1]-t[:,0]]
    lo,hi=np.quantile((boot@u)/(boot@n)[:,None],[.025,.975],axis=0)
    print(k,' '.join('%+.5f [%.5f,%.5f] %d'%row for row in zip(u.sum(0)/n.sum(),lo,hi,(u>0).sum(0))))
