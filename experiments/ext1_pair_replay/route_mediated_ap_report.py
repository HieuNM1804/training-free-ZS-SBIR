"""Measure the direct and MLP ranking effects at original, independent endpoints."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_mediated_ap-plan.md')=='391dc5c99fb7b8f7910ca1d0fc6bd4a0c7b25ff466d1b85b583261abac914426'
r=np.load(d/'native_support.npz');o=np.load(d/'ordered_spatial.npz');f=np.load(d/'route_mediated_ap.npz')
for t,k in [('code','route_mediated_ap'),('os','ordered_spatial'),('rm','refine_measure'),('nt','native_ties'),('rs','route_symmetric')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ev']==r['ev'] and f['sym']==sha(d/'route_symmetric.npz')
assert f['ref']==sha(d/'native_support.npz') and f['queries']==o['queries'] and f['mx'].max()<1e-6
print(f['gpu'],f['code'],sha(d/'route_mediated_ap.npz'),'mx',f['mx'])
n=np.bincount(r['g'][r['s']])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,x):
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f]'%(label,x[0],lo,hi))
    return lo,hi
def effect(label,v):
    print('wins',int((v>0).sum()),end=' ')
    return stat(label,100*(W@v)/m)
for v in ['z','v']:
    for key in ('both','q','g'):
        t=v+key;a=f[t];e=f[t+'e']
        assert a.shape==(4,25,4) and np.isfinite(a).all() and e.shape==(25,14)
        np.testing.assert_array_equal(a[0],f[v+'both'][0])
        if t=='zboth':
            for j,u in [(0,'NN'),(3,'FF')]:np.testing.assert_allclose(a[j]/n[:,None],o[u]/n[:,None],atol=1.e-6,rtol=0)
        N,F,G,H=a[:,:,0]
        np.testing.assert_allclose(e[:,0],.5*(F-N+H-G),atol=1.e-8,rtol=0)
        np.testing.assert_allclose(e[:,1],.5*(G-N+H-F),atol=1.e-8,rtol=0)
        np.testing.assert_allclose(e[:,2]+e[:,3]+2*e[:,4],e[:,5],atol=1.e-8,rtol=0)
        assert (a[:,:,2]<=a[:,:,0]+1e-6*n).all() and (a[:,:,0]<=a[:,:,3]+1e-6*n).all()
        print(t,f[t+'file'])
        for k,x in zip(['NN','FN','NF','FF'],a):
            print(k,'AP P100 low high',np.round(100*x.sum(0)/n.sum(),7))
        l,_=effect('FN-NN',F-N);ll,_=effect('FN-FF',F-H)
        effect('FF-NN',H-N);effect('NF-NN',G-N)
        effect('FNlow-NNhigh',a[1,:,2]-a[0,:,3]);effect('FNlow-FFhigh',a[1,:,2]-a[3,:,3])
        effect('direct',e[:,0]);effect('mediated',e[:,1]);effect('interaction',H-G-F+N)
        x=(W@e).T
        rho=-x[4]/x[2]
        stat('rho',rho)
        hc,_=stat('above class shuffle',rho+x[6]/x[2])
        hs,_=stat('above source shuffle',rho+x[7]/x[2])
        _,u=stat('R',x[5]/x[2])
        print('queries FF>NN FN>FF FN>NN % and mean abs AP effects',np.round(100*x[8:,0]/m[0],5))
        print('specific class,source; contracts; MLP blocks improvement',hc>0,hs>0,u<1,min(l,ll)>0)
    for j,k in enumerate(['FN','NF','FF'],1):
        y=f[v+'both'][j,:,0];q=f[v+'q'][j,:,0];g=f[v+'g'][j,:,0]
        effect(v+' '+k+' two-domain interaction',y-q-g+N)
