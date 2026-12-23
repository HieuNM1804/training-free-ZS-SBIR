from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial-plan.md')=='20e957cf1e887632dc88b8bba4399673b5f47caf3f68d53504d2940c9d34dcb2'
r=np.load(d/'radial.npz');m=np.load(d/'mass_swap.npz');f=np.load(d/'mass_profile.npz')
assert r['code']==sha(p.with_name('radial.py'))
for k in ['sketch','photo','source','evaluator']:assert r[k]==m[k]
y=r['y'];s=r['src'];np.testing.assert_array_equal(s,f['s']);np.testing.assert_array_equal(y,m['y'])
a=r['a'].astype(float);assert a.shape==(4,14179,3) and np.isfinite(a).all();np.testing.assert_allclose(a[:2,:,:2],m['ap'][1],atol=1.e-7)
print(r['gpu'],r['code'],sha(d/'radial.npz'))
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);wt=1/np.bincount(s)[s];tags=['CG','CC','CR','RR']
def stat(name,v,weights=np.ones(len(y))):
    t=np.bincount(y,v*weights);n=np.bincount(y,weights);l,h=np.quantile(100*(W@t)/(W@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(name,100*t.sum()/n.sum(),l,h,sum(t>0)));return l>0
for j,tag in enumerate(tags):print(tag,'mAP P100 source',*(100*a[j,:,:2].mean(0)),100*np.average(a[j,:,2],weights=wt))
for i,j in [(1,0),(2,1),(3,2),(3,1)]:
    for k,key in enumerate(['AP','P100','source']):stat(tags[i]+' minus '+tags[j]+' '+key,a[i,:,k]-a[j,:,k],wt if k==2 else np.ones(len(y)))
checks=[a[3,:,0].mean()>=.7139]
for tag in ['zero','recorded']:
    q=np.load(d.parent/'ext1-visual-error-audit/results'/(tag+'.npz'));np.testing.assert_array_equal(q['class_id'],y);checks.append(stat('RR AP minus '+tag,a[3,:,0]-q['ap_p'][:,0]))
b=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(b['class_id'],y)
stat('RR AP minus B1',a[3,:,0]-b['explicit_b1'][:,0]);print('screening',all(checks))
