from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'write_pair-plan.md')=='0054e71f8a7c0da8179ecc57fa0934e8ebdc7f517171ae20dba4cf8dd105ed8d'
a=np.load(d/'redraw_peak.npz');b=np.load(d/'ink_vote.npz');c=np.load(d/'word_collision.npz');y=c['y'];r=np.load(d/'write_pair.npz')
assert r['code']==sha(p.with_name('write_pair.py')) and r['cache']==b['cache'] and r['err']<2e-6
n,l,t,g,h=r['x'].astype(float).T;v=b['x'][:,0,:2];np.testing.assert_allclose(n,v.prod(1),atol=1e-9);np.testing.assert_array_equal(l+n,v[:,0]);assert np.isfinite(r['x']).all()
m=(a['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(n>=2)
print(r['gpu'],r['err'],'hard',m.sum(),'all correct in hard',(m&(l==0)).sum());assert m.sum()==1345
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
for mask in (m&(l>0),(n>0)&(l>0)):
    N=np.bincount(y[mask],minlength=25);print('queries',mask.sum(),'classes',(N>0).sum())
    for name,z in [('same',t),('other',g),('attention',h),('same-other',t-g),('same-attention',t-h)]:
        a1=np.bincount(y[mask],z[mask],minlength=25);ci=np.quantile((w@a1)/(w@N),[.025,.975]);print(name,'%.6f [%.6f %.6f]'%(a1.sum()/N.sum(),*ci))
        if name.startswith('same'):passed &= ci[0]>(.5 if name=='same' else 0.)
print('pass',passed)
