from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'halves.npz';r=np.load(f);assert sha(f)=='3a23c1e2641b82eb0b4bc60e948a7cc8e0d2338e65d32b5878b99229ee9fd85e'
assert r['code']==sha(here.with_name('halves.py')) and r['ref']==sha(d/'span.npz')
z=np.load(d/'span.npz');x=r['tot'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(25,4,2) and (abs(x)<=n[:,None,None]+1e-9).all()
assert r['half'].shape==(17100,) and set(r['half'])=={0,1}
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
for j,tag in enumerate(['raw','orthogonal to label']):
    print(tag);a,b,c,e=x[:,:,j].T
    for key,v in [('own',a),('wrong',b),('same class',c),('peer',e),('peer-class',e-c),('class-wrong',c-b),('own-peer',a-e)]:show(key,v)
