from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'refshift-plan.md')=='08d67bd8776eea7629cae04991f649c39857973c2cfab7d882d70cd2621f3410'
r=np.load(d/'refshift.npz');print(sha(d/'refshift.npz'),r['gpu'],r['err'])
assert sha(here.with_name('refshift.py'))==r['code'] and r['err']<1e-6
assert r['cache']==np.load(d/'basis.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']; ap=z['ap_p'][:,0]
assert np.abs(r['fixed'][:,0]-ap).max()<1e-6
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,u):
    h=np.bincount(y,weights=u)
    print(k,'%.5f [%.5f, %.5f] %d/25'%(100*u.mean(),*np.quantile(100*(w@h)/(w@n),[.025,.975]),(h>0).sum()))
for i in ('0','1','2'):
    a={}
    for name in ('S','P','U','V','D'):
        u=r[name+i].astype(float);assert u.shape==(14179,2) and np.isfinite(u).all()
        print(name+i,np.round(100*u.mean(0),5));a[name]=u[:,0]-ap
        show('delta',a[name])
    show('U contribution',(a['U']+a['S']-a['V'])/2)
    show('V contribution',(a['V']+a['S']-a['U'])/2)
    for j in ('UV','SP','SD','SU'):show(j,a[j[0]]-a[j[1]])
show('drop whole class - E',r['S0'][:,0]-r['S1'][:,0])
