"""Photo-normalization decomposition. Labeled counterfactuals are never retrieval methods."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_scale-plan.md')=='348a39e3da8cbc5f71a8c24c5c522ba5959967b91644541d0640a909b858eafd'
f=np.load(d/'refine_scale.npz');r=np.load(d/'native_support.npz');a=np.load(d/'refine_audit.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('refine_scale.py')) and f['ref']==sha(d/'native_support.npz')
g=r['g'];s=r['s'];y=g[s]
x=f['x'];m=f['M'];H=f['H'];factor=f['a'].astype(float);Q=f['Q']
assert x.shape==(14179,4) and H.shape==factor.shape==(17100,) and Q.shape==(14179,)
assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1.0000001
assert f['err'].max()<2.e-6
np.testing.assert_allclose(factor,1/(1+((32520/601)**.5-1)*H),atol=2.e-6,rtol=0)
np.testing.assert_allclose(m,np.bincount(g,np.log(factor))/np.bincount(g),atol=1.e-9,rtol=0)
print(f['gpu'],f['code'],sha(d/'refine_scale.npz'))
print('identity error q/g',f['err'])
print('h M D z mAP',np.round(x.mean(0)*100,6))
for k,col in [('root',0),('candidate',3)]:
    t=a[k];err=100*(x[:,col]-t[:,0])
    q=np.maximum(0,np.maximum(t[:,2]-x[:,col],x[:,col]-t[:,3]))
    print(k,'mean err / mean abs / max abs, outside ties >4e-7, max excess',np.round([err.mean(),abs(err).mean(),abs(err).max()],6),sum(q>4e-7),round(100*q.max(),6))
print('geometric factor by class min/median/max',np.round(np.quantile(np.exp(m),[0,.5,1]),5))
print('between-class log factor variance share',round(m[g].var()/np.log(factor).var(),6))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(n,z,keep=y>=0):
    t=np.bincount(y[keep],z[keep],minlength=25);w=np.bincount(y[keep],minlength=25)
    den=boot@w;sel=den>0
    lo,hi=np.quantile(100*(boot[sel]@t)/den[sel],[.025,.975])
    print('%s %+.5f [%.5f, %.5f] %d/%d'%(n,100*t.sum()/w.sum(),lo,hi,sum(t>0),sum(w>0)))
M=(x[:,1]-x[:,0]+x[:,3]-x[:,2])*.5
D=(x[:,2]-x[:,0]+x[:,3]-x[:,1])*.5
np.testing.assert_allclose(M+D,x[:,3]-x[:,0],atol=1e-13,rtol=0)
mq=np.bincount(601*y+r['Wqt'],minlength=25*601).reshape(25,601)
mg=np.bincount(601*g+r['Wgt'],minlength=25*601).reshape(25,601)
ok=(mq.argmax(1)==mg.argmax(1))[y]
for keep in (y>=0,ok,~ok):
    print('queries',keep.sum())
    for n,v in [('total',M+D),('M',M),('D',D),('M-D',M-D)]:
        stat(n,v,keep)
print('class mean H sketch/photo, geom a, M D')
for j,name in enumerate(np.load(d/'radial_loss.npz')['names']):
    print(name,*np.round([Q[y==j].mean(),H[g==j].mean(),np.exp(m[j]),100*M[y==j].mean(),100*D[y==j].mean()],4))
