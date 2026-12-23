from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'condition.npz';r=np.load(f);assert sha(f)=='904d244e2035e8dad6af3229f1486c61533a698ea8c9fd2338fe8717eada7fd0'
assert r['code']==sha(here.with_name('condition.py')) and r['ref']==sha(d/'span.npz')
z=np.load(d/'span.npz');x=r['tot'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(25,4,4) and (abs(x)<=n[:,None,None]+1e-9).all()
assert r['half'].shape==(17100,) and set(r['half'])=={0,1}
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
h=np.load(d/'halves.npz');assert np.array_equal(h['half'],r['half'])
np.testing.assert_allclose(h['tot'],x[:,:,:2],rtol=0,atol=1e-8)
for j,tag in enumerate(['raw','orthogonal to label','orthogonal to query','orthogonal to both']):
    print(tag);a,b,c,e=x[:,:,j].T
    for key,v in [('own',a),('wrong',b),('same class',c),('peer',e),('peer-class',e-c),('class-wrong',c-b),('own-peer',a-e)]:show(key,v)
