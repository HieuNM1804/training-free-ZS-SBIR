"""Compare observed rank-controlled energy with peer and unrelated patch subspaces."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'span.npz'
assert sha(f)=='ece95436192a35d569e79735702a1ccf1d63714c2a7a5e9872c82e78f216eb2f'
r=np.load(f);assert r['code']==sha(here.with_name('span.py')) and r['ref']==sha(d/'readgate.npz')
assert r['freeze']=='725fc0013b57b600e93eb062c2f6a26550cd206cb28c8ccfefe1d871edcc2ffb'
x=r['x'];i,j,k,l=r['indices'].T;assert np.isfinite(x).all() and x.shape==(14178,4,2) and x.min()>=0 and x.max()<=1 and r['minimum']>0
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];s=z['source_id']
assert np.array_equal(np.sort(i),np.flatnonzero(z['peer_count'])) and (y[i]!=y[j]).all() and (y[i]==y[k]).all() and (s[i]!=s[k]).all() and (s[i]==s[l]).all() and (i!=l).all()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=(W@np.bincount(y[i],v))/(W@np.bincount(y[i]));print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))])

f=d/'plane.npz';assert sha(f)=='b7c88eef0ae7380bddeef2db99ffc25f72625ae809638fa0e4a93906eb799be9'
b=np.load(f);assert b['code']==sha(here.with_name('plane.py')) and all(b[u]==r[u] for u in ['ref','freeze','cache'])
assert np.array_equal(b['indices'],r['indices']) and b['minimum']>0
X=b['x'];assert X.shape==(14178,4,4,2) and X.min()>=0 and X.max()<=1
for a,tag in enumerate(['sketch','photo']):
    for h,mode in enumerate(['none','query','other','peer']):
        print(tag,mode);own,wrong,other,peer=X[:,h,:,a].T
        for key,t in [('own',own),('wrong',wrong),('other source',other),('peer',peer),('own-wrong',own-wrong),('own-other',own-other),('own-peer',own-peer)]:show(key,t)
