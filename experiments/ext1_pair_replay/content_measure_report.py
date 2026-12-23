"""Ext-1 only. Compare the controlled readout and unchanged benchmark."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'content_measure-plan.md')=='a89f12cb14d64d80698c292453715e63d89b1eafe7fadcd8521e460102fc5789'
r=np.load(d/'content_measure.npz');f=np.load(d/'radial.npz');pair=np.load(d/'paired_rivals.npz')
assert r['code']==sha(p.with_name('content_measure.py')) and r['base']==f['code'] and r['err']<1e-5
for name in ('evaluator','photo','sketch'):np.testing.assert_array_equal(f[name],r[name])
a=r['x'].astype(float);y=r['y'];s=r['s'];m=r['m'];att=r['att'].astype(float)
assert a.shape==(14179,2,3) and np.isfinite(a).all() and np.isfinite(att).all()
np.testing.assert_array_equal(s,f['src']);np.testing.assert_array_equal(y,f['y']);np.testing.assert_array_equal(s,pair['s'])
np.testing.assert_allclose(a[:,0],f['a'][3],rtol=0,atol=4e-7)
print('GPU',r['gpu'],'code',r['code'],'npz',sha(d/'content_measure.npz'),'error',r['err'])
blank=np.load(d/'white_effect.npz');mask=blank['white'];n=mask.sum(1)
assert np.all((m==n[:,None])|~mask)
print('white',np.percentile(n,[0,10,50,90,100]),'other repeats',((m>1)&~mask).any(1).sum())
assert np.allclose((1/m).sum(1),np.round((1/m).sum(1)))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(nm,z,cls=y,w=None):
    if w is None:w=np.ones(len(z))
    t=np.bincount(cls,w*z,minlength=25);nn=np.bincount(cls,w,minlength=25)
    lo,hi=np.quantile(100*(boot@t)/(boot@nn),[.025,.975])
    val=100*t.sum()/nn.sum()
    print(nm,'%.6f [%.6f, %.6f] %d'%(val,lo,hi,(t>0).sum()))
    return val,lo
print('base/changed mAP P100 source (query balanced)',100*a.mean(0))
gain,lower=stat('delta R',a[:,1,0]-a[:,0,0])
stat('delta precision',a[:,1,1]-a[:,0,1])
stat('delta source',a[:,1,2]-a[:,0,2],w=1/np.bincount(s)[s])
for name in ['zero','recorded']:
    base=np.load(d.parent/'ext1-visual-error-audit/results'/(name+'.npz'))
    np.testing.assert_array_equal(base['class_id'],y)
    stat('delta '+name,a[:,1,0]-base['ap_p'][:,0])
for idx,key in enumerate(('B1','W0')):stat('delta '+key,a[:,1,0]-pair['ap'][:,idx])
hard=(np.load(d/'redraw_peak.npz')['x'].argmax(2)!=y[:,None]).all(1);assert hard.sum()==2032
stat('delta 2032',a[:,1,0]-a[:,0,0],w=hard)
stat('delta rest',a[:,1,0]-a[:,0,0],w=~hard)
print('attention mass to repeated tokens',np.round(100*att.mean(0),4))
i,j=np.load(d/'paired_depth.npz')['pairs'].T;side=np.sign(n[i]-n[j]);w=(side!=0)/np.bincount(s[i])[s[i]]
print('unequal pairs',np.count_nonzero(side))
for name,z in [('R',a[:,0,0]),('drop',blank['ap'][:,1]),('B1',pair['ap'][:,0]),('W0',pair['ap'][:,1]),('source',a[:,0,2]),('candidate',a[:,1,0]),('repair',a[:,1,0]-a[:,0,0])]:
    diff,low=stat('more vs fewer '+name,side*(z[i]-z[j]),y[i],w)
print('passed',gain>=2 and lower>0 and low>0 and 100*a[:,1,0].mean()>=71.39)
