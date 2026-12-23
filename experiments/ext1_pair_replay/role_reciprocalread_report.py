"""Post-MLP recipient interaction with native and posterior geometry."""
import hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_reciprocalread-plan.md')=='5327312af849806cd77ae7a245f5e66dae51d374a1f81257941513cab4da5641'
f=np.load(d/'role_reciprocalread.npz');r=np.load(d/'role_bridge.npz');a=f['a']
for k,n in [('code','role_reciprocalread'),('se','role_secant'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(n+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck']
assert a.shape==(8,2,25,3) and np.isfinite(a).all() and np.max(f['errors'])<1e-4 and np.allclose(a[:,1],a[0,1])
Z=a[:6,0];C=np.concatenate([np.load(d/'role_recipient.npz')['a'][[0,4,5,6],0],a[6:,0]])
n=a[0,1];assert np.all(n>0)
err=np.max(abs((Z[[0,3]]-r['a'][0,0,[1,0],[1,0],0])/n),axis=(0,1));np.testing.assert_array_equal(Z[0],r['a'][0,0,1,1,0])
# Direct residual endpoint vs reconstructed float32. Report both and bound the deviation.
assert err[:2].max()<1e-5 and err[2]<.0002 and abs((Z[3]-r['a'][0,0,0,0,0]).sum(0)/n.sum(0)).max()<1e-5
print(f['gpu'],sha(d/'role_reciprocalread.npz'),f['errors'],err)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,x):
    v=100*(w@x)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
    print(tag,' '.join('%.4f [%.4f,%.4f]'%tuple(z) for z in parts),(x>0).sum(0))
print('all P@100 source-vs-99')
for k,z in zip(['native','noB','noS','neither','noBswap','noSswap'],Z):show('z '+k,z)
for tag,X in [('z',Z),('cos',C),('z-cos',Z-C)]:
    y,s,b,o,ss,bb=X
    for k,z in [('B',(b-o+y-s)/2),('S',(s-o+y-b)/2),('Sswap',(ss-o+y-bb)/2),('B own-swap',(b-s-bb+ss)/2),('both',y-o),('interaction',y+o-s-b),('S fixed B',y-b),('S no B',s-o)]:show(tag+' '+k,z)

Zdirect=Z.copy();Zdirect[3]=r['a'][0,0,0,0,0]
for tag,X in [('z direct',Zdirect),('z direct-cos',Zdirect-C)]:
    y,s,b,o,ss,bb=X
    show(tag+' S',(s-o+y-b)/2);show(tag+' interaction',y+o-s-b)
