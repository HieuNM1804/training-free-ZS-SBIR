"""Paired class bootstrap and consistency checks for white patch ablation."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'white_effect-plan.md')=='b4a2030fb7b73b298130fe64e94d4528fa559bb368496ff53fc37520a804e9ce'
r=np.load(d/'white_effect.npz');y=r['y'];a=r['ap'];x=r['x'];mask=r['white'];m=np.load(d/'radial.npz')
assert r['base']==m['code'] and r['wc']==sha(p.with_name('weight_cross.py')) and r['code']==sha(p.with_name('white_effect.py'))
for k in ['sketch','photo','y']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_allclose(a[:,0],m['a'][3,:,0],rtol=0,atol=4e-7)
np.testing.assert_allclose(x[:,:,0].sum(1),np.bincount(y,1-a[:,0]),rtol=0,atol=1e-8)
np.testing.assert_allclose((x[:,:,1]-x[:,:,2]).sum(1),np.bincount(y,a[:,1]-a[:,0]),rtol=0,atol=1e-8)
assert np.all(a[:,2]>=a[:,:2].max(1))
np.testing.assert_array_equal(a[~mask.any(1),0],a[~mask.any(1),1])
j=np.load(d/'paired_depth.npz');i,k=j['pairs'].T
np.testing.assert_array_equal((mask[i]&mask[k]).sum(1),j['cnt'][:,0])
bad=(np.load(d/'redraw_peak.npz')['x'].argmax(2)!=y[:,None]).all(1);assert bad.sum()==2032
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('GPU',r['gpu'],'no_white',(~mask.any(1)).sum(),'loss/benefit/harm',x.sum((0,1))*100/len(y))
for M in [y>=0,bad]:
    n=np.bincount(y[M],minlength=25);den=B@n
    print('N',int(M.sum()),'baseline/drop/oracle',100*a[M].mean(0))
    assert den.min()>0
    for c in [1,2]:
        t=np.bincount(y[M],(a[:,c]-a[:,0])[M],minlength=25)
        lo,hi=np.quantile(100*(B@t)/den,[.025,.975])
        print(['base','drop','oracle'][c],'delta/CI95/classes+',100*t.sum()/n.sum(),lo,hi,int(sum(t>0)))
