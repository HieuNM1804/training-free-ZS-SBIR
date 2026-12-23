from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_cancel-plan.md')=='a731814eea8113d071c4d0c6ddc078a6813fc448e1e1fb2bd2efb30cd58561c9'
assert sha(d/'radial_crossing.npz')=='0619c36345f43dd73cd7fbc6a710ff58d413278191c4d03df5fdcfe44c8c0bf9'
r=np.load(d/'radial_crossing.npz');x=r['x'];g=r['g'];n=np.bincount(r['y']);c=np.arange(25)
f=x[:,:,2]/n[:,None];cost=x[:,:,0]-x[:,:,1];err=x[:,:,2]-x[:,:,3]
q=np.load(d/'radial_cancel.npz');v=q['a'];D,H,K=v.T
assert q['photo']==r['photo'] and q['code']==sha(p.with_name('radial_cancel.py'))
np.testing.assert_allclose(K,D*(1-H));m=np.load(d/'mass_profile.npz');np.testing.assert_array_equal(g,m['gl'])
w0=np.sqrt(m['p'][:,0,:49].astype(float));np.testing.assert_allclose(H,1/w0.sum(1)**2,atol=1e-7)
print(q['gpu'],q['code'],sha(d/'radial_cancel.npz'));print('means',v.mean(0),'corr',np.corrcoef(v.T))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);den=boot@n
w=np.zeros((4,)+cost.shape)
for a in c:
 for b in c[c!=a]:
    ids=np.where(g==b)[0];freq=f[(c!=a)&(c!=b)][:,ids].mean(0);ix=ids[np.argsort(freq,kind='stable')];L=len(ix);modes=2 if L%2 else 1
    for k in range(modes):
        i,j=ix[k:k+2*(L//2)].reshape(-1,2).T
        s=np.sign(v[i]-v[j]).T/modes;sd=np.vstack([s,s[0]*(s[0]*s[1]<0)]);w[:,a,i]+=sd;w[:,a,j]-=sd
assert abs(w.sum(2)).max()<1.e-7 and abs(w).max()<=1
for tag,z in zip(['D','H','K','D opposed H'],w):
 for key,metric in [('AP',cost),('rate',2*err/(len(g)-np.bincount(g))[:,None])]:
    t=(z*metric).sum(1);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print(tag,key,'%.6f [%.6f,%.6f] %d/25'%(100*t.sum()/n.sum(),lo,hi,sum(t>0)))
