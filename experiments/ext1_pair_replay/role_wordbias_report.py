"""Null word response and retrieval on Ext-1 only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_wordbias.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_wordbias-plan.md')=='7a2df6a67d373c8be18a12b290e676420556814cb7b06d6d3a96f7b74d2b38fc'
for key,name in [('code','role_wordbias'),('rm','refine_measure'),('orig','role_origin')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ref']==r['ref'] and f['ev']==r['ev'] and f['err']<1e-6
n=f['n'];np.testing.assert_array_equal(n,r['n']);assert n.sum()==14179
v=100*f['sums'];assert v.shape==(4,25,4)
print(f['gpu'],sha(d/'role_wordbias.npz'),f['err'])
np.testing.assert_allclose(v[0],100*r['sums'][-1],atol=.0001,rtol=0)
H=f['gram'];assert H.shape==(52,52) and np.linalg.eigvalsh(H).min()>-1e-7
mask=~np.eye(25,dtype=bool)
for label,i,j in [('sketch',0,0),('photo',26,26),('cross',0,26)]:
    b=H[i:i+26,j:j+26];e=b[:25,:25][mask].mean()
    c=e-b[25,:25].mean()-b[:25,25].mean()+b[25,25]
    print(label,'energy before after, % change',np.round([e,c,100*(c/e-1)],6))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for name,h in zip(('z','sketch','photo','both'),v):
    a=(h-v[0])[:,[0,2]];lo,hi=np.quantile(boot@a/(boot@n)[:,None],[.025,.975],axis=0)
    print(name,h.sum(0)/n.sum())
    print('delta all and @200, CI95, positive classes', ' '.join('%+.4f [%.4f,%.4f] %d'%t for t in zip(a.sum(0)/n.sum(),lo,hi,(a>0).sum(0))))

# Post hoc: measure actual domain separation and average matched-class advantage.
I=np.eye(52);mask=~np.eye(25,dtype=bool);J=np.eye(25)-np.ones((25,25))/25
G0=None
for sq,ph in [(0,0),(1,0),(0,1),(1,1)]:
    Q=I[:25]-sq*I[25];P=I[26:51]-ph*I[51]
    L=Q-P;G=L@H@L.T
    dist=(Q@H@Q.T).diagonal()[:,None]+(P@H@P.T).diagonal()[None,:]-2*Q@H@P.T
    np.testing.assert_allclose(dist.diagonal(),G.diagonal(),atol=1e-10)
    gap=G.mean();align=G.diagonal().mean();m=dist[mask].mean()-align
    if G0 is None:G0=J@G@J;M0=m
    np.testing.assert_allclose(G0,J@G@J,atol=1e-10);np.testing.assert_allclose(m,M0,atol=1e-10)
    print(sq,ph,'mean gap squared, matched, centered, unequal minus matched',np.round([gap,align,align-gap,m],8))
