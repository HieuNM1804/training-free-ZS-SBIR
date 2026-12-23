from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'cap_gain-plan.md')=='9d3a4e9cd79dd040ed8f2fc997f615663a2d78e73aab6ef3937a0e392db22128'
r=np.load(d/'cap_gain.npz');a=np.load(d/'cross_reader.npz');y=r['y'];ap=r['ap'].astype(float)
assert r['code']==sha(p.with_name('cap_gain.py')) and r['parent']==sha(p.with_name('coherent.py')) and r['err']<1e-5
for k in ('weights','evaluator'):assert r[k]==a[k]
assert ap.shape==(14179,2) and np.isfinite(ap).all()
print(sha(d/'cap_gain.npz'),r['gpu'],r['modes'],r['err'],ap.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(key,t):
    v=np.bincount(y,weights=t);ci=np.quantile((w@v)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] positive %d/25'%(t.mean(),*ci,(v>0).sum()));return ci[0]
passed=bool(ap[:,0].mean()>=.7139)
for k in ('zero','recorded'):
    ref=np.load(d.parent/'ext1-visual-error-audit/results'/(k+'.npz'));np.testing.assert_array_equal(y,ref['class_id']);b=ref['ap_p'][:,0].astype(float)
    print(k,100*b.mean());ci=show('gain',100*(ap[:,0]-b));passed=passed and ci>0
show('v Gram',100*(ap[:,0]-np.load(d/'basis.npz')['x'][0,:,2,0]))
e=r['energy'];print('energies',e,'ratio',e[:,0]/e[:,1]);print('gate',passed)
