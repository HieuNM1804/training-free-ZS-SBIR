"""Test the specificity of the interaction across fixed word lists."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_placebo.npz');r=np.load(d/'role_incidence.npz')
assert sha(d/'role_placebo-plan.md')=='7795bd9ea534bad62b1d02882a8dd8415b69d0dca1e98afcd2f1303386147a60'
for key,name in [('code','role_placebo'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ref']==r['ref'] and f['ev']==r['ev'] and f['err']<1e-6 and f['res']<1e-5
n=f['n'];np.testing.assert_array_equal(n,r['n']);assert n.sum()==14179
v=100*f['sums'];assert v.shape==(7,25,2) and f['seeds'].tolist()==[42,43]
print(f['gpu'],sha(d/'role_placebo.npz'),f['err'],f['res'])
u,N,D,Z=100*r['sums'][:,:,:2];np.testing.assert_allclose(v[0],u,atol=.001,rtol=0)
rnd=100*np.load(d/'refine_audit.npz')['random'][:,0].mean();diff=v[3,:,0].sum()/n.sum()-rnd
assert abs(diff)<.001;print('replication seed 42',rnd,diff)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for seed,(a,b,z) in zip(f['seeds'],[v[1:4],v[4:]]):
    print(seed,'N D z',np.stack([a,b,z]).sum(1)/n.sum())
    for tag,t in [('z-U',z-u),('interaction',z+u-a-b),('real minus placebo',Z-z),('interaction contrast',Z-z-N-D+a+b)]:
        lo,hi=np.quantile(boot@t/(boot@n)[:,None],[.025,.975],axis=0)
        print(tag,' '.join('%.5f [%.5f,%.5f] %d'%j for j in zip(t.sum(0)/n.sum(),lo,hi,(t>0).sum(0))))
