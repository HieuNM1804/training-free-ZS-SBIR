from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_quad-plan.md')=='60f62f71cce73c2f85e88276674d7de2881d25ecc22f8d8945ac95fe6c8641a2'
r=np.load(d/'radial_quad.npz');m=np.load(d/'radial.npz');y=r['y'];a=r['a'].astype(float)
assert sha(p.with_name('radial_quad.py'))==r['code'] and r['base']==m['code']
assert a.shape==(2,2,14179,2,2,2,2) and np.isfinite(a).all()
for src,dest in [('s','src'),('y','y')]:np.testing.assert_array_equal(r[src],m[dest])
x=np.load(d/'redraw_peak.npz')['x'];bad=(x.argmax(2)!=y[:,None]).all(1);assert bad.sum()==2032
print(r['gpu'],r['code'],sha(d/'radial_quad.npz'))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in [~(y<0),bad]:
 n=np.bincount(y[mask]);den=boot@n;assert min(den)>0
 def show(tag,z):
    t=np.bincount(y[mask],z[mask],minlength=25);q=(boot@t)/den
    print(tag,'%.6f [%.6f, %.6f]'%(t.sum()/n.sum(),*np.quantile(q,[.025,.975])),(t>0).sum())
 print('mask',sum(mask));out=[]
 for nm,u in zip(['F','R'],a):
    z=u.mean(0);print(nm,'seeds max',abs(u[0,mask].mean(0)-u[1,mask].mean(0)).max())
    ss,sp,ps,pp=z.reshape(len(y),4,2,2).transpose(1,0,2,3);gap=(ss+pp-sp-ps)/2
    print('SS SP PS PP, single/double rates and margins',z[mask].mean(0).reshape(4,4))
    for k in (0,1):
        show(nm+str(k)+' gap pp',100*gap[:,k,0]);show(nm+str(k)+' gap margin',gap[:,k,1]);show('SS-SP pp',100*(ss-sp)[:,k,0]);show('PS-SS pp',100*(ps-ss)[:,k,0])
    out.append(gap)
 show('R-F double gap pp',100*(out[1]-out[0])[:,1,0]);show('R-F double gap margin',(out[1]-out[0])[:,1,1]);
