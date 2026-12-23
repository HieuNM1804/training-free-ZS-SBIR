"""Position-preserving permutations for the residual ink direction."""
import numpy as np,hashlib
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'uniform.npz';r=np.load(f);assert sha(f)=='1b340948f46249f8b86ca951e328b287b08bcf2eae73359dd9c0bdab859c405e'
z=np.load(d/'span.npz');assert r['code']==sha(here.with_name('uniform.py')) and r['ref']==sha(d/'span.npz') and r['cache']==z['cache']
x=r['x'];i=z['indices'][:,0];assert x.shape==(14178,3,3,2) and abs(x).max()<=1
np.testing.assert_allclose(x[:,2,0,0],np.load(d/'ink.npz')['x'][i,3],atol=2e-10)
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=(W@np.bincount(y,v))/(W@np.bincount(y));print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((np.bincount(y,v)>0).sum()))
print(len(i),'mean lower upper positive_classes')
for j,label in enumerate(['raw','remove y','remove plane']):
    for k,tag in enumerate(['center','ranking']):
        print(label,tag);a,b,c=x[:,j,:,k].T
        for key,v in [('own',a),('wrong',b),('same',c),('own-wrong',a-b)]:show(key,v)
