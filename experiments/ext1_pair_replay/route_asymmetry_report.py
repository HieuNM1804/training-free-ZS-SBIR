"""Post hoc paired class interaction, with the destination-specific scale stated explicitly."""
from pathlib import Path
from hashlib import sha256
import numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_asymmetry-plan.md')=='4de0abcf69bfa2ab1921cd228f35bfedfeb7a0dddf390377926b05e31b02293c'
assert sha(d/'route_totals.npz')=='3dcc32b59feeded372dbfe165a72ba9533829030465c0a6604747783f59a1310'
R=np.load(d/'route_totals.npz');r=np.load(d/'native_support.npz')
assert R['ref']==sha(d/'native_support.npz')
g=r['g'];s=r['s'];A=np.stack([R[k][:,:,2:]/np.bincount(l)[None,:,None] for k,l in [('q',g[s]),('g',g)]])
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])/25
def stats(name,Z):
    pair=Z[1]-Z[0]
    lo,hi=np.quantile(pair[1:],[.025,.975])
    print('%s sketch %+.6f photo %+.6f diff %+.6f [%+.6f, %+.6f]'%(name,Z[0,0],Z[1,0],pair[0],lo,hi))
for k,tag in enumerate(['all','O','E']):
    for j in [0,5]:
        print(tag,'centered',bool(j))
        means=B@A[:,k,:,j:j+5]
        raw=[]
        for u,v,label in [(4,3,'spatial'),(2,1,'full')]:
            den=means[:,:,u]
            assert den.min()>0
            gap=den-means[:,:,v]
            stats(label,gap)
            stats(label+' fraction',gap/den)
            raw.append(gap)
        stats('interaction',raw[0]-raw[1])
