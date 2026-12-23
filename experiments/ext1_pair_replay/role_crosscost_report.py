from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_crosscost.npz');r=np.load(d/'native_support.npz')
for k,t in [('code','role_crosscost'),('rt','role_tangent'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(t+'.py'))
print(f['gpu'],f['code'],sha(d/'role_crosscost.npz'))
y=f['y'];ap=f['ap'];x=f['x'];n=np.bincount(y);np.testing.assert_array_equal(y,r['g'][r['s']]);assert x.shape==(14179,2,2,4) and np.isfinite(x).all() and x.min()>=0
u=np.load(d/'role_tangent.npz')['x'];v=np.load(d/'refine_measure.npz')['x']
ref=np.stack([u[:,2,0],u[:,1,0],v[:,0]],1)
print('AP max error',abs(ref-ap).max(0));np.testing.assert_allclose(ref,ap,atol=1e-6,rtol=0)
np.testing.assert_allclose(ap[:,:1]-ap[:,1:],(x[:,:,0]-x[:,:,1]).sum(2),atol=1e-10,rtol=0)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,t,b):
    w=100*(W@np.bincount(y,t))/(W@np.bincount(y,b))
    print(label,round(w[0],6),np.round(np.quantile(w[1:],[.025,.975]),6))
for j,tag in enumerate(['Mq','z']):
    print(tag,'gain and harm mAP',100*x[:,j].mean(0))
    a,b=x[:,j].transpose(1,0,2);one=np.ones_like(y)
    for z,t in [('gain',a),('harm',b)]:
        stat('total '+z,t.sum(1),one);stat(z+' one share',t[:,0],t.sum(1));stat(z+' far share',t[:,3],t.sum(1))
    stat('net',(a-b).sum(1),one);stat('net far',(a-b)[:,3],one)
