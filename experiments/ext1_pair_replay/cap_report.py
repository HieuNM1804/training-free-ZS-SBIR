from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'cap.npz';r=np.load(f);assert sha(f)=='319d0800ca502efdad6959746c4a2dc4cdf75c5494be8ae1fb1d20a6bb822a90'
assert r['code']==sha(here.with_name('cap.py')) and r['ref']==sha(d/'arc.npz')
assert np.array_equal(r['cache'],np.load(d/'arc.npz')['cache']) and r['err']<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);I=np.arange(n);assert x.shape==(14179,4)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
base,q,g,b=x.T;ref=z['ap_p'][:,0];err=abs(base-ref)
assert np.isfinite(x).all() and (x>=0).all() and (x<=1+1e-12).all()
assert np.all(x[:,1:]+1e-10>=x[:,:1]) and np.all(b+1e-10>=np.maximum(q,g))
print('max mean error vs official',err.max(),err.mean(),'count',sum(b<ref))
assert err.mean()<1e-5
for tag,v in [('double',base),('sketch',q),('photo',g),('joint',b)]:
    show(tag,v);show('delta',v-base)
show('joint minus target',b-.7139)
