"""Position-preserving permutations for the residual ink direction."""
import numpy as np,hashlib
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'ink.npz';r=np.load(f);assert sha(f)=='519858eab6dd51afbc57b0b2de25a232d1476f64276b4fd72984abf6e41ef262'
assert r['code']==sha(here.with_name('ink.py')) and r['ref']==sha(d/'span.npz') and r['cache']==np.load(d/'span.npz')['cache']
x=r['x'];i=r['ids'];assert x.shape==(14179,4) and np.array_equal(i,np.arange(14179)) and abs(x).max()<=1
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=(W@np.bincount(y,v))/(W@np.bincount(y));print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((np.bincount(y,v)>0).sum()))
print(len(i),'mean lower upper positive_classes')
a,b,c,u=x.T
for tag,t in [('ink',a),('random',b),('position',c),('uniform',u),('ink-random',a-b),('ink-position',a-c)]:show(tag,t)
