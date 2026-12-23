from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'one_direction-plan.md')=='26babd8095436b5a50725ba9d68e2570f55810ce828722a7e5cabfdcf268c29f'
a=np.load(d/'one_direction.npz');b=np.load(d/'word_collision.npz');r=np.load(d/'tied_exact.npz')
assert a['code']==sha(p.with_name('one_direction.py')) and a['err']<1e-6
for k in ('cache','evaluator'):assert a[k]==r[k]
y,gl,src=b['y'],b['gl'],b['src'];x=a['x']*100;h=a['chosen']
assert x.shape==(14179,2,7) and h.shape==(14179,2) and np.isfinite(x).all()
np.testing.assert_array_equal(y,r['y']);np.testing.assert_array_equal(y,gl[src]);assert (gl[h[:,0]]==y).all() and (gl[h[:,1]]!=y).all() and (h[:,0]!=src).all()
s=np.argsort(src);assert (np.diff(h[s],axis=0)[np.diff(src[s])==0]==0).all()
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y)
def show(label,z):
 t=np.bincount(y,z);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(label,'%.6f [%.6f %.6f] %d/25'%(t.sum()/N.sum(),*ci,(t>0).sum()))
print(a['gpu'],len(np.unique(src)),a['err']);show('MVP',r['ap'].astype(float)*100)
for k in range(2):
 print('same' if k==0 else 'other');fix,new,c0,c1,worst,f,u=x[:,k].T
 np.testing.assert_array_equal(a['x'][:,k,5],r['base']);assert (worst<=u+.00003).all()
 assert abs(fix+c0+f-100).max()<.00003 and abs(new+c1+u-100).max()<.00003
 for name,z in zip(('fix','new','shared0','shared1','forced','F','direction'),x[:,k].T):show(name,z)
 show('shared effect',c0-c1);show('delta F',u-f);show('forced-F',worst-f);show('vs MVP',u-r['ap'].astype(float)*100)
show('forced same - unforced other',x[:,0,4]-x[:,1,6])
