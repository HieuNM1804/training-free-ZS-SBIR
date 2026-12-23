from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'ordinal_projection-plan.md')=='692ad1c7f9462dca6f05e1eac7314488f11a50d28c45e6094b7c019a0800b7f1'
a=np.load(d/'ordinal_projection.npz');b=np.load(d/'mass.npz');y=a['y'];x=a['ap'].astype(float);shift=a['shift']
assert a['code']==sha(p.with_name('ordinal_projection.py')) and a['err']<2e-6 and a['test']<1e-7
for k in ('weights','evaluator','cache','y'):np.testing.assert_array_equal(a[k],b[k])
assert x.shape==shift.shape==(14179,3,2) and np.isfinite(x).all() and np.isfinite(shift).all() and shift[:,:2].min()>-1e-6
print(sha(d/'ordinal_projection.npz'),a['gpu'],a['err'],a['test'],a['fallback']);print('mAP P100',x.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y)
def show(label,v):
    z=np.bincount(y,v);ci=np.quantile((w@z)/(w@N),[.025,.975]);print(label,'%.7f [%.7f %.7f] %d/25'%(v.mean(),*ci,(z>0).sum()));return ci[0]
u=x[:,0,0];passed=u.mean()>=.7139
for name in ('zero','recorded'):
    f=np.load(d.parent/'ext1-visual-error-audit/results'/(name+'.npz'));np.testing.assert_array_equal(y,f['class_id']);v=f['ap_p'][:,0].astype(float);lo=show(name,100*(u-v));passed &= lo>0
    if name=='zero':F=v
G=1-np.load(d/'gram_common.npz')['x'][2].sum(1);B=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(y,B['class_id'])
for name,v in [('mass-kept',x[:,1,0]),('nearest-ray',x[:,2,0]),('Gram',G),('moment',b['ap'][:,0,0]),('B1',B['explicit_b1'][:,0])]:show('vs '+name,100*(u-v))
for j,label in enumerate(('main','mass-kept','ray')):
    good,bad=shift[:,j].T;show(label+' positive',good);show(label+' negative',bad);show(label+' difference',good-bad)
show('margin vs mass-kept',(shift[:,0]-shift[:,1])@[1.,-1.]);print('gate',passed)
