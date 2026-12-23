"""Which orders falsify additive attention/MLP margins under every monotone reparametrization?"""
from pathlib import Path
from hashlib import sha256
from itertools import product
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_xor-plan.md')=='1fee237d41cc083e76af3038e55242d5d0e1e513e36422e4b6749a1e05fb9aa2'
r=np.load(d/'native_support.npz');o=np.load(d/'route_mediated_ap.npz');f=np.load(d/'route_xor.npz')
for t,k in [('code','route_xor'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['sym']==sha(d/'route_symmetric.npz') and f['ref']==sha(d/'native_support.npz') and f['rank']==sha(d/'route_mediated_ap.npz')
print(f['gpu'],f['code'],sha(d/'route_xor.npz'),'cupy',f['cupy'])
g=r['g'];n=np.bincount(g[r['s']]);a=np.bincount(g)
expected=n*a*(len(g)-a)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,v):
    x=100*(W@v)/m
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.7f [%.7f, %.7f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
def pattern(i):return format(i,'04b')[::-1]
feasible=set()
for s,D,M in product(range(-4,5),repeat=3):
    y=np.array([s,s+D,s+M,s+D+M])
    if not (y==0).any():feasible.add(int((y<0)@(2**np.arange(4))))
assert set(range(16))-feasible=={6,9}
print('strict signs ruled out',sorted(pattern(i) for i in set(range(16))-feasible))
for t in ('z','v'):
    h=f[t];c=h[:,:,0];x=h[:,:,1:]
    assert h.shape==(25,32,5) and np.isfinite(h).all() and h.min()>=0 and f[t+'err'][0]<1.e-6
    np.testing.assert_array_equal(c.sum(1),expected)
    bits=(np.arange(32)[:,None]>>np.arange(4))&1
    assert (x*(1-bits)).max()==0
    score=n[:,None]-x.sum(1);official=o[t+'both']
    assert (official[:,:,2].T<=score+1.e-6*n[:,None]).all() and (score<=official[:,:,3].T+1.e-6*n[:,None]).all()
    if t=='z':
        np.testing.assert_allclose(score,np.load(d/'route_factor.npz')['both0'][0],atol=1.e-8,rtol=0)
    contrib=x@np.array([-1,1,1,-1])
    np.testing.assert_allclose(contrib.sum(1),score@np.array([1,-1,-1,1]),atol=1.e-8,rtol=0)
    total=contrib.sum(1);strict=contrib[:,:16];ties=contrib[:,16:].sum(1)
    pos=strict[:,6];neg=strict[:,9];only=strict[:,4]
    print(t,'pairs',int(expected.sum()),'tied',int(c[:,16:].sum()),'errors',f[t+'err'])
    print('AP',100*score.sum(0)/n.sum())
    print('pattern count, 4 costs and net I')
    for i in range(16):
        print(pattern(i),int(c[:,i].sum()),np.round(100*x[:,i].sum(0)/n.sum(),6),round(100*strict[:,i].sum()/n.sum(),6))
    print('tie costs',100*x[:,16:].sum((0,1))/n.sum())
    print('strict XOR share of losses % by state',100*x[:,[6,9]].sum((0,1))/x.sum((0,1)))
    print('NF-only share of NF losses %',100*x[:,4,2].sum()/x[:,:,2].sum())
    l,_=stat('full',total)
    stat('strict FN and NF wrong',pos);stat('strict NN and FF wrong',neg)
    stat('strict XOR net',pos+neg);stat('strict NF only',only)
    stat('strict remainder',total-ties-pos-neg-only)
    stat('tied net',ties)
    for name,v in [('XOR',pos+neg),('NF only',only)]:
        u,_=stat(name+' minus half',v-.5*total)
        print('majority',l>0 and u>0)

    persistent=x[:,15,0]
    stat('persistent AP loss',persistent)
    stat('persistent minus half loss',persistent-.5*x[:,:,0].sum(1))
    v=100*(W@persistent)/(W@x[:,:,0].sum(1))
    print('persistent share %',v[0],np.quantile(v[1:],[.025,.975]))
