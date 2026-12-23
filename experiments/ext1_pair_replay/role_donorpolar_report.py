"""Reproduce the change of sign and separate alignment and stretch."""
import hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_donorpolar-plan.md')=='9265308349c916fde4f56b58ff99fe41f0d3382945706c04d58659e0b41e486c'
f=np.load(d/'role_donorpolar.npz');r=np.load(d/'role_donorprompt.npz');a=f['a']
assert sha(d/'role_donorprompt.npz')=='41299fed1f46c71aa8dff79b3a099b06594df110d7141f15835e096cec02070b'
assert f['code']==sha(p.with_name('role_donorpolar.py')) and all(np.array_equal(f[k],r[k]) for k in ('sample','src','link','rm','ev','ref','ck'))
assert a.shape==(6,3,5,25,4) and np.isfinite(a).all() and f['errors'].max()<1e-10
print(f['gpu'],sha(d/'role_donorpolar.npz'),f['errors'],f['sv'][[0,-1]])
print('max diff by seed and condition',100*abs((a[:2]-r['a'][[3,2]]).mean(3)).max(axis=(1,2)))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])*4
c=a.mean(1);gap=c[:,1]-c[:,3];far=c[:,2]-c[:,4]
def show(tag,x):
 v=w@x;parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
 print(tag,' '.join('%.4f [%.4f,%.4f]'%tuple(z) for z in parts),(x>0).sum(0))
print('mAP P100 win99 win98')
for i,name in enumerate(['I','M','Q','Hs','Hp','norm']):
 print(name,'native sn sf pn pf',c[i,:,:,0].mean(1)*100)
 show(name+' near',gap[i]);show(name+' far',far[i])
for i,tag in [(3,'Hs'),(4,'Hp')]:
 x,m,q,h=gap[[0,1,2,i]]
 show(tag+' stretch',(h-x+m-q)/2);show(tag+' rotation',(q-x+m-h)/2);show(tag+' stretch-rotation',h-q)
show('norm-M',gap[-1]-gap[1]);show('M-I',gap[1]-gap[0]);show('rescale',gap[1]-(r['a'][2,:,1]-r['a'][2,:,3]).mean(0))
