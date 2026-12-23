"""Source-excluded category transfer from the five last-block probes."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_transfer-plan.md')=='164cd4254675366339c9bca688f0cad1d86dcbb9393cddacc6e1a487774b3567'
r=np.load(d/'native_support.npz');f=np.load(d/'route_totals.npz')
assert f['raw']=='821eeb67373e936e5b741009c312eeb70fdb1a4d00f23e131c4ae20266225fb4'
if (d/'route_transfer.npz').exists():
    import sys,io
    sys.path.insert(0,str(p.parent))
    from route_totals import compress
    u=np.load(io.BytesIO(compress((d/'route_transfer.npz').read_bytes(),(d/'native_support.npz').read_bytes())))
    for k in f.files:
        if k in ('q','g'):np.testing.assert_allclose(f[k],u[k],rtol=0,atol=1e-10)
        else:np.testing.assert_array_equal(f[k],u[k])
for t,c in [('code','route_transfer'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(c+'.py'))
assert f['fixed']=='caa7f762f987036e8841fcb4ee332661bf3bc4f84018f68a6bb4524c9afb6b3c'
assert f['fr']=='725fc0013b57b600e93eb062c2f6a26550cd206cb28c8ccfefe1d871edcc2ffb'
assert f['ref']==sha(d/'native_support.npz') and f['err'][0]<1.e-10 and f['err'][1:].max()<1.e-5
print(f['gpu'],f['code'],f['raw'],'errors',f['err'])
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
g=r['g'];s=r['s']
tags=['U','N','F','N-U','F-U']
passed=[]
for k,y in [('q',g[s]),('g',g)]:
    X=f[k];assert X.shape==(3,25,12) and np.isfinite(X).all()
    np.testing.assert_allclose(X[0,:,0],X[1:, :,0].sum(0),atol=1.e-9,rtol=0)
    n=np.bincount(y);den=B@n
    def stat(label,v):
        num=v
        lo,hi=np.quantile((B@num)/den,[.025,.975])
        z=num.sum()/n.sum()
        print(label,'%+.7f [%.7f, %.7f] %d/25'%(z,lo,hi,sum(num>0)))
        return z,lo,hi
    for part,V in zip(['all','O','E'],X):
        mass=V[:,0]
        print(k,part,'mean mass, width',np.round([mass.sum()/len(y),V[:,1].sum()/len(y)],7))
        A=V[:,2:].reshape(25,2,5)
        for j in range(2):
            a=A[:,j,:]
            print('centered',bool(j))
            for t,name in enumerate(tags):
                z,lo,hi=stat(name,a[:,t])
                if part=='all' and t==4:passed.append((lo if j==0 else z)>0)
            for u,v in [(4,3),(4,0),(2,1),(2,0),(3,0)]:
                z,lo,hi=stat(tags[u]+' vs '+tags[v],a[:,u]-a[:,v])
                if part=='all' and u==4:passed.append((lo if j==0 else z)>0)
print('spatial preference gate',len(passed),all(passed))
