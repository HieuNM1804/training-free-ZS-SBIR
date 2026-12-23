from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'source_order-plan.md')=='b8858a8db943fce0f9791e4bf62ca4ac488d56b200e268c2eee3549cde1d075d'
r=np.load(d/'source_order.npz');f=np.load(d/'radial.npz');s=r['s'];g=r['g'];y=g[s];x=r['x']
assert r['base']==f['code'] and r['code']==sha(p.with_name('source_order.py'))
for k in ('sketch','photo'):np.testing.assert_array_equal(f[k],r[k])
np.testing.assert_array_equal(s,f['src']);np.testing.assert_array_equal(y,f['y'])
np.testing.assert_allclose(x[:,[5,1]],f['a'][3][:,[0,2]],rtol=0,atol=4e-7)
for k in (6,9):np.testing.assert_allclose(x[:,k:k+3].sum(1),1-x[:,5],rtol=0,atol=1e-10)
assert np.min(x[:,6:])>-1.e-10
n=np.bincount(g)[y];np.testing.assert_allclose(1+(1-x[:,2])*(n-1)+(1-x[:,3])*(len(g)-n),x[:,0],atol=1e-8)
v=np.column_stack([x[:,1:6],x[:,3]-x[:,4],x[:,6:9],x[:,9:12],x[:,8]-x[:,11],(x[:,0]<=100).astype(float)])
pred=np.load(d/'redraw_peak.npz')['x'].argmax(2)==y[:,None];bad=~pred.any(1);good=pred[:,-1];assert bad.sum()==2032
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(r['code'],r['gpu'])
def report(ids,vals,w):
    c=y[ids];den=boot@np.bincount(c,w,minlength=25);assert den.min()>0
    print('N',len(ids),len(np.unique(s[ids])))
    for nm,z in zip('within99 withinAll sourceWin othersWin AP excess npS nSp Snp npR nRp Rnp advantage top100'.split(),vals.T):
        t=np.bincount(c,w*z,minlength=25);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print(nm,'%.5f [%.5f, %.5f] %d'%(100*t.sum()/w.sum(),lo,hi,(t>0).sum()))
for mask in (y>=0,bad,~bad):report(np.where(mask)[0],v[mask],np.ones(mask.sum()))
i,j=np.load(d/'paired_depth.npz')['pairs'].T
s1=np.r_[i,j];s2=np.r_[j,i];ok=good[s1]&bad[s2];u=s1[ok];w=s2[ok];assert len(u)==5903
report(u,v[u]-v[w],1/np.bincount(s[u])[s[u]])
