"""Check attribution under two rank-only scales against the original endpoints."""
from pathlib import Path
from hashlib import sha256
from itertools import permutations
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_quantile-plan.md')=='e6e80a2a87e3b5d7b87317ae82dbd2080f8c5293a2e0839e2200bf1b7cb85c42'
r=np.load(d/'radial_quantile.npz');g=np.load(d/'radial_location.npz');y=r['y'];a=r['a'].astype(float)
assert sha(p.with_name('radial_quantile.py'))==r['code'] and a.shape==(14179,2,8)
for k in ['sketch','photo','y','evaluator','base']:np.testing.assert_array_equal(r[k],g[k])
np.testing.assert_array_equal(a[:,:,[0,7]],np.repeat(r['end'][:,None],2,axis=1))
e=abs(r['end']-g['end']);print(r['gpu'],r['code'],sha(d/'radial_quantile.npz'));print('error',e.max(0),e.mean(0));assert e.max()<1e-6
v=np.zeros((len(y),2,3))
for order in permutations(range(3)):
    j=0
    for k in order:
        h=j+(1<<k);v[:,:,k]+=(a[:,:,h]-a[:,:,j])/6;j=h
np.testing.assert_allclose(v.sum(2),a[:,:,7]-a[:,:,0],atol=1.e-12)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);den=boot@np.bincount(y)
def show(tag,z):
    t=np.bincount(y,z);q=(boot@t)/den
    print(tag,'%.6f [%.6f, %.6f]'%(z.mean(),*np.quantile(q,[.025,.975])),(t>0).sum())
print('endpoints',a.mean(0)[:,[0,7]]*100)
for name,part in [('uniform',v[:,0]),('normal',v[:,1]),('uniform-normal',v[:,0]-v[:,1])]:
    c,pos,neg=part.T*100
    for k,z in [('center',c),('pos',pos),('neg',neg),('both',pos+neg),('center-both',c-pos-neg)]:show(name+' '+k,z)
