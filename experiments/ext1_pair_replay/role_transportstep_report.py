"""Audit one frozen extrapolation against the current z and its control."""
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_transportstep.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_transportstep-plan.md')=='fa638f14265869a3d6654f08be43fc309a481ca289347cf8d9daa60198c38957'
for k,v in [('code','role_transportstep'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
assert f['ref']==r['ref'] and f['ev']==r['ev'] and f['err']<1e-6
n=f['n'];np.testing.assert_array_equal(n,r['n']);assert n.sum()==14179 and f['sums'].shape==(3,25,4)
np.testing.assert_allclose(f['sums'][0],r['sums'][-1],atol=1e-6,rtol=0)
ref=np.load(d/'role_frontier.npz')['a'][0].sum(1)
np.testing.assert_allclose(f['sums'][0,:,0]/n,ref[:,1]/n,atol=1e-6,rtol=0)
print(f['gpu'],sha(d/'role_transportstep.npz'),f['err'])
X=100*f['sums'][:,:,[0,2]];w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def show(tag,x):
    lo,hi=np.quantile((w@x)/(w@n)[:,None],[.025,.975],axis=0)
    print(tag,' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(x.sum(0)/n.sum(),lo,hi,(x>0).sum(0))))
print('AP P100 AP200 P200')
for k,x in zip(['z','free','constrained'],f['sums']):print(k,x.sum(0)*100/n.sum())
for k,v in [('free-z',X[1]-X[0]),('constrained-z',X[2]-X[0]),('constrained-free',X[2]-X[1])]:show(k,v)
