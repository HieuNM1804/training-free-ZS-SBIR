from pathlib import Path
import numpy as np,hashlib,json
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'flat_origin-plan.md')=='ab4cd6640175da9404a37b975eb889db0c3c1b514fda9ca36e0957b1467844af'
r=np.load(d/'flat_origin.npz');p=d.parent/'ext1-visual-error-audit/results'
print(sha(d/'flat_origin.npz'),r['gpu'],r['err'])
assert r['code']==sha(here.with_name('flat_origin.py')) and r['err']<1e-5
assert r['cache']==np.load(d/'refshift.npz')['cache']
for k,s in [('frozen','experiments/ext1_visual_error_audit/mvp/freeze.py'),('evaluator','experiments/text_visual_fusion/evaluate.py')]:assert r[k]==sha(here.parents[2]/s)
z=np.load(p/'zero.npz');y=z['class_id'];a=z['ap_p'][:,0].astype(float)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,t):
    h=np.bincount(y,weights=t*100);lo,hi=np.quantile((w@h)/(w@n),[.025,.975]);print(k,'%.5f [%.5f, %.5f] %d/25'%(100*t.mean(),lo,hi,(h>0).sum()));return lo
for name in ['flat','ref','same']:
    assert np.isfinite(r[name]).all() and r[name].shape==(14179,2)
    print(name,'mAP P100',np.round(100*r[name].astype(float).mean(0),6))
f,g,h=[r[k][:,0].astype(float) for k in ['flat','ref','same']]
b=np.load(p/'recorded.npz');assert np.array_equal(b['query_index'],z['query_index'])
lo=show('zero',f-a);lt=show('historic',f-b['ap_p'][:,0]);show('vs XG',f-np.load(d/'basis.npz')['x'][0,:,2,0])
show('ref-U',g-np.load(d/'refshift.npz')['U1'][:,0]);show('same-ref',h-g);show('flat-same',f-h);show('flat-ref',f-g)
print('gate',bool(f.mean()>=.7139 and min(lo,lt)>0))
