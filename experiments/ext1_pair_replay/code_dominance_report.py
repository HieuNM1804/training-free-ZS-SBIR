from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'code_dominance-plan.md')=='92978f21f2f52b5fb65c16225f24894e48bcc10eb2ba7b449722b79b896b6b83'
f=np.load(d/'code_dominance.npz')
assert f['code']==sha(p.with_name('code_dominance.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==sha(p.with_name('native_ties.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['err']<1e-10
x=f['x'];assert x.shape==(25,3,9) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,0].sum(1),1.,atol=1e-12,rtol=0)
a=np.load(d/'code_inverse.npz')['rawpair'][:,1];b=np.load(d/'code_pair.npz')['logz'][:,1]
print(f['gpu'],f['code'],sha(d/'code_dominance.npz'),'log identity',f['err'])
tol=x[:,:,5:].sum(1).max()
print('near ties upper bound fraction within class',tol)
np.testing.assert_allclose(x[:,:,1].sum(1),a,rtol=0,atol=tol+1e-10)
np.testing.assert_allclose(x[:,:,4].sum(1),b,rtol=0,atol=tol+1e-10)
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,t,w=np.ones(25)):
    den=B@w;sel=den>0
    lo,hi=np.quantile(100*(B[sel]@t)/den[sel],[.025,.975])
    print(key,'%.6f [%.6f, %.6f] %d/%d'%(100*t.sum()/w.sum(),lo,hi,sum(t>0),sum(w>0)))
    return lo>0
def report(name,v):
    print(name,'share, raw / uniform / prior / log',round(v[:,0].mean(),6),np.round(100*v[:,1:5].sum(0)/v[:,0].sum(),6))
    stat('raw-log global',v[:,1]-v[:,4])
    stat('raw-log within',v[:,1]-v[:,4],v[:,0])
    stat('prior-log within',v[:,3]-v[:,4],v[:,0])
allv=x.sum(1);common=x[:,1:].sum(1);other=x[:,0]
report('all',allv);report('different',other);report('same',common)
report('same but not majority',x[:,1]);report('same, majority at all four',x[:,2])
a=common[:,0];b=other[:,0]
yes=stat('same minus half loss',(common[:,1]-common[:,4])-.5*(allv[:,1]-allv[:,4]))
stat('overlap-weighted same minus different gap',b*(common[:,1]-common[:,4])-a*(other[:,1]-other[:,4]),a*b)
strong=stat('prior uniform-limit vs log',allv[:,3]-allv[:,4])
print('common accounts for majority',yes,'weak-evidence limit better',strong)
