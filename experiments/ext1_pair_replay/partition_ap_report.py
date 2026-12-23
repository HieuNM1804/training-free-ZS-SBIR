from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'partition_ap-plan.md')=='02d249c58c76a234549b808047ceead00c1fee7fcb6d863dec33ba12cd650bb1'
r=np.load(d/'partition_ap.npz');q=np.load(d/'refshift.npz')
assert r['cache']==q['cache'] and r['code']==sha(here.with_name('partition_ap.py'))
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,a,b=np.ones(len(y))):
    z=(w@np.bincount(y,weights=a))/(w@np.bincount(y,weights=b))
    print(k,'%.6f [%.6f, %.6f]'%(a.sum()/b.sum(),*np.quantile(z,[.025,.975])))
print(sha(d/'partition_ap.npz'),r['gpu'])
for name,p0,p1 in [('initial',q['fixed'],q['U1']),('proxy',q['U1'],np.load(d/'flat_origin.npz')['flat'])]:
    assert np.isfinite(r[name]).all() and r[name].shape==(14179,6)
    x,b,w0,t,b2,w2=r[name].T
    print(name,np.round([x.mean(),b.mean(),w0.mean(),t.mean()],8))
    for k,a,g in [('start',x,p0),('end',t,p1)]:
        e=np.abs(a-g[:,0]);print(k,e.max(),e.mean(),(e>1e-5).sum());assert e.mean()<1e-5
    show('between share',b2,b2+w2);show('total',100*(t-x))
    show('between',50*(b-x+t-w0));show('within',50*(w0-x+t-b));show('between-within',100*(b-w0))
