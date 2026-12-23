"""Class bootstrap on the same source-balanced quartets across readouts."""
import numpy as np
from pathlib import Path
from hashlib import sha256
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_sourceorder-plan.md')=='8a99c9cad5fbfb2db21295bf83254d52f86dd375294ebe0b00b57bc3ddf81e30'
f=np.load(d/'role_sourceorder.npz');r=np.load(d/'native_support.npz')
assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck']
for key,name in zip(['code','spec','rm','ang'],['role_sourceorder','role_spectrum','refine_measure','role_angular']):assert f[key]==sha(p.with_name(name+'.py'))
x=f['scores'].astype(float);assert x.shape==(6,2,300,2,3) and (x>=0).all() and (x<=1).all()
i,j=np.triu_indices(25,1);w=np.random.default_rng(42).multinomial(25,[.04]*25,5000);W=w[:,i]*w[:,j];W=W/W.sum(1)[:,None]
print(f['gpu'],sha(d/'role_sourceorder.npz'),'forward reverse assignment')
def show(name,a):
    y=a.mean(1);l,h=np.quantile(W@y,[.025,.975],axis=0)
    print(name,' '.join('%+.4f [%.4f,%.4f]'%t for t in zip(y.mean(0),l,h)),'halves',np.round(a.mean(0).T,4).tolist())
for tag,t in zip(['source','independent'],100*x.transpose(1,0,2,3,4)):
    print(tag,np.round(t.mean((1,2)),5));a,b,c,e,u,v=t;S=(c-a+e-b)/2;P=(b-a+e-c)/2
    np.testing.assert_allclose(S-P,c-b);np.testing.assert_allclose(S+P,e-a)
    for k,z in [('sketch',S),('photo',P),('S-P',S-P),('both',e-a),('CLS last',v-u)]:show(k,z)
    z=S-P;show('domain role',np.stack([(z[:,:,0]+z[:,:,1])/2,(z[:,:,0]-z[:,:,1])/2],2))
