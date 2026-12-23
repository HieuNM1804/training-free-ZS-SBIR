"""Conditional paired bootstrap of repeated recipient-matched donor contrasts."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_donorprompt-plan.md')=='cde9156c2c37acadac09b0a54c968d62f64156cccedd21023023edddc2e1e1ce'
f=np.load(d/'role_donorprompt.npz');r=np.load(d/'role_paireddonor.npz');a=f['a']
for key,file in [('code','role_donorprompt'),('link','role_link'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(file+'.py'))
assert all(f[k]==r[k] for k in ('ck','ref','rm','ev'))
t=np.load(d/'radial.npz');ix=np.arange(2500)
assert a.shape==(4,3,5,25,4) and np.isfinite(a).all() and len(np.unique(f['src']))==2500
for x,n,l in f['sample']:
 assert np.array_equal(t['src'][x],f['src']) and np.array_equal(t['y'][x],ix//100)
 assert (n//100==ix//100).all() and (l//100!=ix//100).all()
 for j in [n,l]:assert np.array_equal(np.sort(j),ix) and (j!=ix).all()
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])*4
print(f['gpu'],sha(d/'role_donorprompt.npz'),'mAP P100 win99 win98')
def show(tag,x):
 v=w@x;parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
 print(tag,' '.join('%.4f [%.4f,%.4f]'%tuple(z) for z in parts),(x>0).sum(0))
for tag,V in zip(['z','photo','linear','cos','z-photo','z-linear','linear-cos'],[*a,a[0]-a[1],a[0]-a[2],a[2]-a[3]]):
 print(tag,'native SN SF PN PF by seed',np.round(V[:,:,:,0].mean(-1)*100,4))
 y,sn,sf,pn,pf=V.mean(0)
 for label,D in [('near',sn-pn),('far',sf-pf),('interaction',sn-pn-sf+pf),('domain',(sn+sf-pn-pf)/2)]:show(tag+' '+label,D)
