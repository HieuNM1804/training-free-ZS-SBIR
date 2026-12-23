from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'selection_sums.npz';r=np.load(f);assert sha(f)=='6791b99c5836063c2ea4cc73700e68bf04072c8c821dd65e5446a0a20d7ee6fb'
z=np.load(d/'span.npz');assert r['code']==sha(here.with_name('selection.py')) and r['ref']==sha(d/'uniform.npz') and r['cache']==z['cache']
x=r['sums'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(25,3,3,4) and np.array_equal(n,r['n'])
np.testing.assert_allclose(x[:,:,0,0],np.stack([np.bincount(y,v) for v in np.load(d/'uniform.npz')['x'][:,:,0,1].T],1),atol=2e-7)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
for j,label in enumerate(['raw','remove y','remove plane']):
    for k,tag in enumerate(['uniform','correction','control']):
        print(label,tag);a,b,c,e=x[:,j,k].T
        for key,v in [('own',a),('wrong',b),('same class',c),('peer',e),('peer-class',e-c),('class-wrong',c-b)]:show(key,v)

raw=d/'selection.npz'
assert sha(raw)==str(r['source'])
with np.load(raw) as obs:
    assert all(obs[key]==r[key] for key in ('code','ref','cache'))
    scores=obs['x']
    np.testing.assert_allclose(np.stack([scores[y==c].sum(0) for c in range(25)]),x,rtol=0,atol=1e-10)
