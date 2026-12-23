"""Matched factorial pooling comparison on Ext-1, paired class bootstrap."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
r=np.load(d/'mass_swap.npz');g=np.load(d/'role.npz');c=np.load(d/'bisector_full.npz');y=r['y']
assert sha(d/'mass_swap-plan.md')=='57a22c1a441aa0cf7419461a63dfd2216939c2826ee44db25750116f56369bb8'
assert r['code']==sha(p.with_name('mass_swap.py'))
for k in ['source','photo','sketch','evaluator']:assert r[k]==c[k]
np.testing.assert_array_equal(y,g['y']);np.testing.assert_array_equal(g['cache'],[r['sketch'].item(),r['photo'].item()])
x=r['ap'].astype(float);assert x.shape==(2,2,14179,2) and np.isfinite(x).all()
print(r['gpu'],r['code'],sha(d/'mass_swap.npz'));print(x.mean(2)*100)
for v,z in [(x[0,0],g['row'][:,0]),(x[1,1],c['ap'])]:
    diff=(v-z)*100;print('replication mean, max abs',diff.mean(0),abs(diff).max(0));assert abs(diff[:,0].mean())<.01
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,z):
    t=np.bincount(y,z);lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(k,100*z.mean(),lo,hi,sum(t>0)));return lo>0
for j,label in enumerate(['AP','P100']):
    gg,gc,cg,cc=x[:,:,:,j].reshape(4,-1);print(label)
    for k,v in [('sketch G',cg-gg),('sketch C',cc-gc),('photo G',gc-gg),('photo C',cc-cg),('interaction',cc-cg-gc+gg),('photo minus sketch',gc-cg),('CC minus GG',cc-gg)]:show(k,v)
for tag in ['zero','recorded']:
    q=np.load(d.parent/'ext1-visual-error-audit/results'/(tag+'.npz'));np.testing.assert_array_equal(q['class_id'],y);show('CC AP minus '+tag,x[1,1,:,0]-q['ap_p'][:,0])
b=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(b['class_id'],y)
show('CC AP minus B1',x[1,1,:,0]-b['explicit_b1'][:,0])
