from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'distractor_trade-plan.md')=='5cfc23d13024232a6774c8b1aad510f6fdd691abf15d297c65696e671cba0da7'
a=np.load(d/'distractor_trade.npz');b=np.load(d/'cross_distractor.npz');y=np.load(d/'word_collision.npz')['y'];x=a['x'];N=np.bincount(y)
assert a['code']==sha(p.with_name('distractor_trade.py')) and a['base']==sha(d/'cross_distractor.npz') and x.shape==(14179,19)
assert abs(x[:,0]+b['x'][:,0]-1).max()<1e-8 and np.isfinite(x).all()
np.testing.assert_array_equal(np.flatnonzero(a['flags'][0]),np.unique(b['j']))
print(a['gpu'],a['flags'].sum(1),'tie changes',(a['flags'][0]!=a['flags'][1]).sum())
w=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
def show(label,v):
 t=np.bincount(y,v*100);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(label,'%.6f [%.6f %.6f] %d/25'%(v.mean()*100,*ci,(t>0).sum()))
for k in (1,10):
 freq,wins,pairs,ap,top,topg,ref,ref100,refg=x[:,k:k+9].T
 assert (pairs>0).all() and (wins<=pairs).all() and (wins>=0).all()
 for lab,v in [('share',freq),('win-50',wins/pairs-.5),('AP',ap),('expected',ref),('excess',ap-ref),('first100',top-ref100),('top100',topg-refg)]:show(lab,v)
