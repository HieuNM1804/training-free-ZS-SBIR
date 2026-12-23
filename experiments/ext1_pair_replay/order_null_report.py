from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'order_null-plan.md')=='404e5e3ea7a372970eb8ac808390a679ff2a8eba3c05a4ab974ddd612a39e240'
a=np.load(d/'order_null.npz');b=np.load(d/'pair_cone.npz');y=b['y'];x=b['x'];z=a['x'];L=np.load(d/'gram_common.npz')['x'][0].astype(float).sum(1)
assert a['code']==sha(p.with_name('order_null.py')) and a['cache']==b['cache'] and a['err']<2e-6
np.testing.assert_array_equal(a['y'],y);assert np.isfinite(z).all() and (z>=0).all() and (z<=1).all()
assert np.all(z[:,::2]<=L[:,None]+1e-6) and np.all(z>=np.tile(x[:,:2],(1,2))-1e-10)
hard=(np.load(d/'redraw_peak.npz')['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(np.load(d/'ordered_cone.npz')['x'][:,0]>=2);assert hard.sum()==1345
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in (y>=0,hard):
    N=np.bincount(y[mask],minlength=25);print('n',mask.sum(),'pairs',a['num'][mask].sum(0).astype(int))
    for q,name in enumerate(('random all','random ink','reverse all','reverse ink')):
        for lab,v in [('loss',z[:,q]),('actual minus control',x[:,2+q%2]-z[:,q])]:
            t=np.bincount(y[mask],100*v[mask],minlength=25);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(name,lab,'%.6f [%.6f %.6f] positive %d'%(t.sum()/N.sum(),*ci,(t>0).sum()))
