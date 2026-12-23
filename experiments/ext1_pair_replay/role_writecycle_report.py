"""Check randomized write exchanges on the unchanged Ext-1 evaluation."""
import hashlib
import numpy as np
from pathlib import Path
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_writecycle-plan.md')=='cf46228f6fec740d9e75d988511401a7d2f046b4f45b892514c8adb4c3e83f08'
f=np.load(d/'role_writecycle.npz');r=np.load(d/'role_reciprocalread.npz');a=f['a']
assert sha(d/'role_reciprocalread.npz')=='8e7d01d210487dad4ec59f3fdae5200902e2e387811ed4a55c14ff70a0e03e18'
for k,nm in [('code','role_writecycle'),('se','role_secant'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(nm+'.py'))
assert f['ck']==r['ck'] and f['ref']==r['ref'] and a.shape==(6,2,25,3) and np.isfinite(a).all()
assert np.max(f['errors'])<1e-4
n=r['a'][0,1];assert np.allclose(a[:,1],n)
y,s,b,o=r['a'][:4,0];raw=y+o-s-b
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print(f['gpu'],sha(d/'role_writecycle.npz'),f['errors'],'all P100 source')
def show(tag,x):
    v=100*(w@x)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
    print(tag,' '.join('%.4f [%.4f,%.4f]'%tuple(z) for z in parts),(x>0).sum(0))
show('native',y);show('zero',raw)
for tag,V in [('42',a[:3,0]),('43',a[3:,0]),('mean',(a[3:,0]+a[:3,0])/2)]:
    u,v,k=V;I=y+k-u-v
    for name,X in [('donorB',u),('donorS',v),('both',k),('lossB',y-u),('lossS',y-v),('lossBoth',y-k),('I',I),('zero-I',raw-I)]:show(tag+' '+name,X)
