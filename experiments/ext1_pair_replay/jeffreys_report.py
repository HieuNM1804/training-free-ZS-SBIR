from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'jeffreys-plan.md')=='fe0f960c68201e1e1f1074f10db643dffc675d2a52d67437315877ce64f75da2'
r=np.load(d/'jeffreys.npz');a=np.load(d/'cross_reader.npz');y=r['y'];ap=r['ap'].astype(float)
assert r['code']==sha(here.with_name('jeffreys.py')) and r['err']<1e-5
for k in ('weights','evaluator'):assert r[k]==a[k]
assert ap.shape==(14179,2) and np.isfinite(ap).all() and (r['length']>0).all()
print(sha(d/'jeffreys.npz'),r['gpu'],r['err'],ap.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(key,t):
    v=np.bincount(y,weights=t);ci=np.quantile((w@v)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] positive %d/25'%(t.mean(),*ci,(v>0).sum()));return ci[0]
passed=bool(ap[:,0].mean()>=.7139)
for k in ('zero','recorded'):
    ref=np.load(d.parent/'ext1-visual-error-audit/results'/(k+'.npz'));np.testing.assert_array_equal(y,ref['class_id']);b=ref['ap_p'][:,0].astype(float)
    print(k,100*b.mean());ci=show('gain',100*(ap[:,0]-b));passed=passed and ci>0
for k,x in [('raw',r['raw']),('norm',r['length']),('cos',r['raw']/r['length'])]:
    print(k,x.mean(1,dtype=float));show(k,x[1]-x[0])
print('gate',passed)
