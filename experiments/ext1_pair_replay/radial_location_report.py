"""Exact three-component decomposition. Uses only post-ranking diagnostics."""
from pathlib import Path
from hashlib import sha256
from itertools import permutations
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_location-plan.md')=='da10057eca3d8db2c4ba58560f8cf8ae50222b3231a6e004691de01d7512c3e5'
r=np.load(d/'radial_location.npz');m=np.load(d/'radial.npz');y=r['y'];a=r['a'].astype(float);b=r['b'].astype(float)
assert sha(p.with_name('radial_location.py'))==r['code'] and r['base']==m['code']
for k in ['sketch','photo','y','evaluator']:np.testing.assert_array_equal(r[k],m[k])
f=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');np.testing.assert_array_equal(f['class_id'],y)
ref=np.stack([f['ap_p'][:,0],m['a'][3,:,0]],1);end=r['end'];x=np.load(d/'redraw_peak.npz')['x'];bad=(x.argmax(2)!=y[:,None]).all(1)
assert bad.sum()==2032 and a.shape==(14179,2,8)
print(r['gpu'],r['code'],sha(d/'radial_location.npz'))
for tag,z in [('direct',end),('within RMS',a[:,0,[0,7]]),('total RMS',a[:,1,[0,7]])]:
    e=abs(z-ref);print(tag,'max',e.max(0),'mean abs',e.mean(0));assert e.mean()<1.e-5
v=np.zeros((len(y),2,3))
for order in permutations(range(3)):
    j=0
    for k in order:
        h=j+(1<<k);v[:,:,k]+=(a[:,:,h]-a[:,:,j])/6;j=h
np.testing.assert_allclose(v.sum(2),a[:,:,7]-a[:,:,0],atol=1.e-12)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in [y>=0,bad]:
 n=np.bincount(y[mask]);den=boot@n;assert min(den)>0
 def show(tag,z):
    t=np.bincount(y[mask],z[mask],minlength=25);q=(boot@t)/den
    print(tag,'%.6f [%.6f, %.6f]'%(t.sum()/n.sum(),*np.quantile(q,[.025,.975])),(t>0).sum())
 print('mask',sum(mask));print('endpoint AP',100*end[mask].astype(float).mean(0))
 show('top class pp',100*np.diff((b[:,:,0]>0).astype(float),axis=1)[:,0]);show('margin RMS',b[:,1,1]-b[:,0,1])
 for j,name in enumerate(['within','total']):
    c,pos,neg=v[:,j].T*100
    for k,z in [('center',c),('pos',pos),('neg',neg),('center-both',c-pos-neg),('pos-neg',pos-neg)]:show(name+' '+k,z)
