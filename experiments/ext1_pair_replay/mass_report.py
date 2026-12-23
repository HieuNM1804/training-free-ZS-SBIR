from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'mass-plan.md')=='b1a80da6113d6e68840b07e311f860f275f88be9816b894dc5a1b48556b19318'
r=np.load(d/'mass.npz');a=np.load(d/'word_collision.npz');y=r['y'];ap=r['ap'].astype(float)
assert r['code']==sha(p.with_name('mass.py')) and r['err']<2e-6 and r['cache']==np.load(d/'avnull.npz')['cache']
for k in ('weights','evaluator'):assert r[k]==a[k]
assert ap.shape==(14179,2,2) and np.isfinite(ap).all()
print(sha(d/'mass.npz'),r['gpu'],r['err'],ap.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,t,c):
    v=np.bincount(c,weights=t,minlength=25);n=np.bincount(c,minlength=25);ci=np.quantile((w@v)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] positive %d/25'%(t.mean(),*ci,(v>0).sum()));return ci[0]
x=ap[:,0,0];passed=bool(x.mean()>=.7139)
for k in ('zero','recorded'):
    ref=np.load(d.parent/'ext1-visual-error-audit/results'/(k+'.npz'));np.testing.assert_array_equal(y,ref['class_id']);b=ref['ap_p'][:,0].astype(float)
    print(k,100*b.mean());ci=show('gain',100*(x-b),y);passed=passed and ci>0
G=1-np.load(d/'gram_common.npz')['x'][2].sum(1);B=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(y,B['class_id'])
for k,u in [('Gram',G),('uniform',ap[:,1,0]),('B1',B['explicit_b1'][:,0].astype(float))]:show(k,100*(x-u),y)
t=r['concentration'];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T;s=a['src'];assert (s[i]==s[j]).all();v,c=np.unique(s[i],return_inverse=True);g=100*(x-G)
show('concentrated - diffuse',np.bincount(c,weights=np.sign(t[i]-t[j])*(g[i]-g[j]))/np.bincount(c),a['gl'][v]);print('gate',passed)
