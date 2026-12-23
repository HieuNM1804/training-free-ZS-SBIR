"""Matched directional comparison of already evaluated positive and negative loss."""
import hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_coherence-plan.md')=='9c3c8295b1b14497315ead7ec03b53d952c75b765aea66b421c85a92350783f4'
f=np.load(d/'role_coherence.npz');r=np.load(d/'refine_ambiguity.npz');native=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('role_coherence.py')) and f['ref']==r['ref']==sha(d/'native_support.npz') and f['rm']==r['rm'] and f['err']<1e-9
ell=np.log(f['length'].astype(float));np.testing.assert_array_equal(f['length'],np.load(d/'role_euclidread.npz')['length'][0])
word,peak,mass,collision,raw,adjusted=f['a'];g=native['g'].astype(int);y=g[native['s']]
assert np.all(np.isfinite(f['a']))
print(f['gpu'],sha(d/'role_coherence.npz'),f['err'])
L=r['loss'][0,:2]*1e4/len(y);ids=word.astype(int)+33121*g
ix=np.random.default_rng(42).permutation(len(g));ix=ix[np.lexsort((ell[ix],ids[ix]))]
i,j=np.concatenate([b[:len(b)//2*2].reshape(-1,2) for b in np.split(ix,np.flatnonzero(np.diff(ids[ix]))+1)]).T
assert (ids[i]==ids[j]).all() and len(np.unique(np.r_[i,j]))==len(i)*2
m=np.max([abs(z[i]-z[j]) for z in (ell,peak,mass)],0)<=.01
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for name,b in [('primary',m),('all',np.ones_like(m)),('collision',m&(abs(collision[i]-collision[j])<=.01))]:
 u,v=i[b],j[b];c=g[u];n=np.bincount(c,minlength=25);den=w@n
 print(name,len(u),sum(n>0),'mean gaps',np.round([abs(z[u]-z[v]).mean() for z in (ell,peak,mass,collision)],6))
 for tag,z in [('orth',adjusted),('raw',raw)]:
  sign=np.sign(z[u]-z[v]);print(tag,'ties',(sign==0).sum())
  for key,h in zip(('P','N'),L):
   x=np.bincount(c,sign*(h[u]-h[v]),minlength=25);l,t=np.quantile((w@x)[den>0]/den[den>0],[.025,.975]);print(key,'%.8f [%.8f,%.8f]'%(x.sum()/len(u),l,t),sum(x<0))
