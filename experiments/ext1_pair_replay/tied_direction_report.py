from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'tied_direction-plan.md')=='7eeea15b806afc031c7601098e7586a170122fca24dde0d5c6b1d760c81cf25a'
a=np.load(d/'tied_exact.npz');b=np.load(d/'ordinal_projection.npz');x=a['x']*100;y=a['y']
assert a['code']==sha(p.with_name('tied_exact.py')) and a['err']<1e-7
for k in ('cache','evaluator','y'):np.testing.assert_array_equal(a[k],b[k])
np.testing.assert_array_equal(a['ap'],b['ap'][:,0,0])
np.testing.assert_array_equal(a['base'],np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'][:,0])
assert x.shape==(14179,16) and x.min()>=0 and np.isfinite(x).all()
e=abs(100-b['ap'][:,0,0].astype(float)*100-x.sum(1));print('AP max, mean (points)',e.max(),e.mean(),a['err'],a['fallback'],a['gpu']);assert e.max()<1e-4
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y);k=np.arange(16)
for grp,flag in [('all',k>=0),('new',k>=8),('shared',k<8)]:
    print(grp)
    def cost(mask):return x[:,flag&mask].sum(1)
    def show(label,v):
        z=np.bincount(y,v);ci=np.quantile((w@z)/(w@N),[.025,.975]);print(label,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(z>0).sum()))
    own,same,other=[cost(k&f>0) for f in (4,2,1)];show('loss',cost(k>=0))
    for lab,z in [('own',own),('same',same),('other',other),('own-same',own-same),('same-other',same-other)]:show(lab,z)
    for m,lab in enumerate(('neither','same only','own only','both')):show(lab,cost((k&6)==2*m))
    np.testing.assert_allclose(own-same,cost((k&6)==4)-cost((k&6)==2),atol=1e-11)
    show('same not other',cost((k&3)==2));show('other not same',cost((k&3)==1));show('both same other',cost((k&3)==3))
    show('all three',cost((k&7)==7));show('none of three',cost((k&7)==0))
    print('share own same other',np.round(np.array([own,same,other]).mean(1)/cost(k>=0).mean(),5))
