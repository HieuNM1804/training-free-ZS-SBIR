"""Query-class bootstrap conditional on the measured references, development only."""
from pathlib import Path
import numpy as np,hashlib,json
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'native_shift-plan.md')=='db82abc81936f429f9c09510eb5dedad1ddf595d723072f8df6524ea008f0f59'
assert sha(d/'native_shift.npz')=='08bee1b99a2d4bd36ba398e4fd4066fa927628225b99a698e8aa03f32a93bec0'
r=np.load(d/'native_shift.npz');p=d.parent/'ext1-visual-error-audit/results'
assert r['code']==sha(here.with_name('native_shift.py')) and r['err']<1e-5
assert r['evaluator']==sha(here.parents[2]/'experiments/text_visual_fusion/evaluate.py')
assert r['weights']==json.loads((p/'zero.json').read_bytes())['checkpoint']
z=np.load(p/'zero.npz');y=z['class_id'];prev=np.load(d/'refshift.npz')
for k,v in [('base','fixed'),('S','S1'),('D','D1')]:assert np.max(abs(r['fixed_'+k]-prev[v]))<1e-6
print(r['gpu'],'replay error',r['err']);n=np.bincount(y)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,v):
    h=np.bincount(y,weights=100*v);ci=np.quantile((w@h)/(w@n),[.025,.975]);om=(h.sum()-h)/(n.sum()-n)
    print(k,'%.6f [%.6f, %.6f] positive %d/25 macro %.5f omit [%.5f, %.5f]'%(100*v.mean(),*ci,(h>0).sum(),(h/n).mean(),om.min(),om.max()))
D=[]
for name in ('native','fixed'):
    print(name,'gap',round(r[name+'_gap'].mean(),7));a=[]
    for k in ('base','S','D','loo'):
        u=r[name+'_'+k].astype(float);assert u.shape==(14179,2) and np.isfinite(u).all()
        print(k,np.round(100*u.mean(0),6),'length',round(r[name+'_'+k+'_len'].mean(),7));a.append(u[:,0])
    b,s,t,l=a
    for k,v in [('S-base',s-b),('D-base',t-b),('S-D',s-t),('loo-S',l-s),('loo-base',l-b)]:show(k,v)
    D.append(np.array([s-b,s-t,b,s]))
for k,v in zip(['S gain','S-D','base','S'],D[0]-D[1]):show('native-fixed '+k,v)
