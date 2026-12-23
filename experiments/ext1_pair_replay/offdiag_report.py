from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'offdiag.npz';r=np.load(f);assert sha(f)=='d71069bb9a81c7fe9ea014a5a47a3f6b5f49c017caa1ea2e965ec547c8e08431'
assert r['code']==sha(here.with_name('offdiag.py')) and r['ref']==sha(d/'assignment.npz')
assert np.array_equal(r['cache'],np.load(d/'assignment.npz')['cache']) and r['err']<1e-5
x=r['x'];assert x.shape==(5,25,3) and np.isfinite(x).all()
ref=np.load(d/'assignment.npz')['x'][3,:,1,:];within=ref.diagonal()/9900
across=(ref.sum(1)-ref.diagonal())/(24*10000)
assert np.max(abs(x[0,:,0]-within))<1e-6 and np.max(abs(x[0,:,1]-across+within))<1e-6
assert (x[:,:,2]>=0).all() and (x[:,:,2]<=1).all()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for i,name in enumerate(['a','outside','orbit','shuffle','roll']):
    print(name,'source class pair',x[i].mean(0).round(7))
    for label,v in [('own',x[i]),('outside minus '+name,x[1]-x[i])]:
        if label!='own' and i==1:continue
        s=(W@v)/25;print(label,np.vstack([s[0],np.quantile(s[1:],[.025,.975],axis=0)]).round(7))
