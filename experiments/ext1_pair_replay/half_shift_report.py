"""Reference composition interaction. Query classes resampled with joint indices."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'half_shift-plan.md')=='70d6cee676b1d7f819f171f0a90cda5ca9728826e0f563cdd137ce6654399557'
r=np.load(d/'half_shift.npz');old=np.load(d/'native_shift.npz')
assert sha(here.with_name('half_shift.py'))==r['code'] and r['err']<1e-5
assert r['weights']==old['weights'] and r['evaluator']==old['evaluator']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
g=np.zeros(25);g[np.random.default_rng(42).permutation(25)[:12]]=1
assert np.array_equal(g,r['group']);print(sha(d/'half_shift.npz'),r['gpu'],r['err'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,v):
    h=np.bincount(y,weights=100*v);ci=np.quantile((w@h)/(w@n),[.025,.975]);om=(h.sum()-h)/(n.sum()-n)
    print(k,'%.6f [%.6f, %.6f] positive %d/25 macro %.5f omit [%.5f, %.5f]'%(100*v.mean(),*ci,(h>0).sum(),(h/n).mean(),om.min(),om.max()))
for name in ('native','fixed'):
    dd=[];b=old[name+'_base'][:,0].astype(float);print(name)
    for group in ('same','other'):
        vals=[]
        for k in ('S','D'):
            u=r[name+'_'+group+'_'+k].astype(float);assert u.shape==(14179,2) and np.isfinite(u).all()
            print(group,k,np.round(100*u.mean(0),6));vals.append(u[:,0]);show(k+' vs all',u[:,0]-old[name+'_'+k][:,0])
        s,t=vals;show('S-base',s-b);show('S-D',s-t);dd.append(np.array([s,t,s-t]))
    for k,u in zip(['S','D','interaction'],dd[1]-dd[0]):show('other-same '+k,u)
