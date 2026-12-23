from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'single_ray-plan.md')=='ff00432a9795ab0ad7dd616897c7efc0c93f5a9b84ecddbaeCA528987b1887b3'.lower()
a=np.load(d/'single_ray.npz');b=np.load(d/'pair_barrier.npz');x=a['x']*100;z=b['x'];y=np.load(d/'word_collision.npz')['y'];N=np.bincount(y)
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('single_ray.py')) and x.shape==(14179,198) and np.isfinite(x).all()
f=x[:,196];print(a['gpu'],'stable rank difference mean abs and max',np.abs(f-x[:,197]).mean(),np.abs(f-x[:,197]).max());assert abs(x[:,197]-100*z[:,24]).max()<.0001
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v):
 t=np.bincount(y,v);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(key,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
show('F',f);show('all49',x[:,146]);show('all49-F',x[:,146]-f)
for k in [0,49]:
 old=x[:,k:k+49];ap=x[:,98+k:147+k];r=old.argmax(1);oracle=np.maximum(f,ap.max(1));fixed=old.max(1);t=z[:,:1 if k==0 else 3].sum(1)*100
 assert (fixed<=t+1e-6).all()
 print('prefix' if k==0 else 'patch', 'argmax ties',((old==fixed[:,None]).sum(1)>1).sum())
 show('per-pair',t);show('max fixed',fixed);show('gap',t-fixed);show('AP at max fixed',ap[np.arange(len(x)),r]);show('AP at max fixed-F',ap[np.arange(len(x)),r]-f)
 show('oracle AP without F',ap.max(1));show('oracle AP with F',oracle);show('oracle gain',oracle-f)
 print('beats F',np.sum(oracle>f))
