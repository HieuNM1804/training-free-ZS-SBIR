from pathlib import Path
import hashlib,json,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'blank_path-plan.md')=='3e17d5fe6db8acf82e4bff580e2068e227367023d61597a40bc29de99d12a4ac'
r=np.load(d/'blank_path.npz');x=r['x'];p=d.parent/'ext1-visual-error-audit/results'
assert r['cache']==json.loads((p/'zero.json').read_bytes())['tensors']['sketch']
assert r['code']==sha(here.with_name('blank_path.py')) and r['err']<1e-5
assert np.isfinite(x).all() and x.shape==(4,14179,7)
y=np.load(p/'zero.npz')['class_id'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(sha(d/'blank_path.npz'),r['gpu'],r['err'],'no flat',sum(r['blank']==0))
def show(k,n,b=x[0,:,0]):
    z=w@np.bincount(y,weights=n)/(w@np.bincount(y,weights=b))
    print(k,'%.6f [%.6f, %.6f]'%(n.sum()/b.sum(),*np.quantile(z,[.025,.975])))
for label,v in zip(('U','flat','paths','beta'),x):
    print(label)
    show('cos',v[:,2],np.ones(len(y)));show('MSE',v[:,1]);show('oracle',v[:,3]);show('mean MSE',v[:,4]);show('energy',v[:,5]);show('mean energy',v[:,6])
for j in (0,1):show('path minus '+str(j),x[2,:,1]-x[j,:,1])
show('flat minus U',x[1,:,1]-x[0,:,1])
