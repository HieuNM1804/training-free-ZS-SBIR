from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_oracle-plan.md')=='2079009ea41400f3e61d4b8cb0e9efcc0ee0c3e3c335f9ac5c0f773e3f119155'
a=np.load(d/'redraw_peak.npz');b=np.load(d/'ink_vote.npz');c=np.load(d/'word_collision.npz');y=c['y'];r=np.load(d/'redraw_oracle.npz')
assert r['code']==sha(p.with_name('redraw_oracle.py')) and r['evaluator']==c['evaluator'] and r['cache']==b['cache'] and r['err']<2e-6
n,t,g=r['x'].astype(float).T;v=b['x'][:,0,:2];np.testing.assert_allclose(n,v.prod(1),atol=1e-9)
m=(a['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(n>=2)
F=1-np.load(d/'gram_common.npz')['x'][0].astype(float).sum(1)
assert m.sum()==1345 and abs(100*F.mean()-69.1589828)<1e-5
print(r['gpu'],r['err'],'fallback err',abs(F[n==0]-t[n==0]).max());assert np.mean(abs(F[n==0]-t[n==0]))<1e-5
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y)
r2=np.load(d/'count_only.npz');n2,u,k=r2['x'].astype(float).T
assert sha(d/'count_only-plan.md')=='61e7ab892320f4b4530cc0e7f7a5066e449a911986c7a7f6a00aa2c2932698f1'
assert r2['code']==sha(p.with_name('count_only.py')) and r2['err']<2e-6
for name in ['cache','evaluator']:assert r2[name]==r[name]
np.testing.assert_array_equal(n,n2);assert (k<=n).all()
for mask in (m,n>0):
    print('queries',mask.sum(),'on group F count full random recall',*(round(100*float(z[mask].mean()),5) for z in (F,u,t,g,k/np.maximum(n,1))))
    for name,z in [('count-F',u-F),('full-count',t-u),('count-random',u-g)]:
        a1=np.bincount(y,100*z*mask);ci=np.quantile((w@a1)/(w@N),[.025,.975]);print(name,'%.6f [%.6f %.6f] positive %d/25'%(a1.sum()/len(y),*ci,(a1>0).sum()))
