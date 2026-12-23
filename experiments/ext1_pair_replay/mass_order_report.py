from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'mass_order-plan.md')=='d1408c6b41a00a168cd8c793471c00208298e279e8afc4547dcc10370d5653bc'
a=np.load(d/'mass_order.npz');b=np.load(d/'pair_cone.npz');c=np.load(d/'order_null.npz');y=b['y'];x=b['x'];z=a['x'];L=np.load(d/'gram_common.npz')['x'][0].astype(float).sum(1)
assert a['code']==sha(p.with_name('mass_order.py')) and a['cache']==b['cache'] and a['err']<2e-6
np.testing.assert_array_equal(a['y'],y);assert np.isfinite(z).all() and (z>=0).all() and (z<=1).all()
assert np.all(z[:,2]<=L+1e-6) and np.all(z>=np.tile(x[:,:2],(1,2))-1e-10)
assert (z[:,2:]<=x[:,2:]+1e-12).all() and (a['num'][:,2:]<=b['num'][:,2:]).all()
hard=(np.load(d/'redraw_peak.npz')['x'].argmax(2)[:,[0,-1]]!=y[:,None]).all(1)&(np.load(d/'ordered_cone.npz')['x'][:,0]>=2);assert hard.sum()==1345
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in (y>=0,hard):
    N=np.bincount(y[mask],minlength=25);print('n',mask.sum(),'pairs',a['num'][mask].sum(0).astype(int))
    for q,name in enumerate(('all','ink')):
        new=z[:,q+2]-z[:,q];old=x[:,q+2]-c['x'][:,q]
        for lab,v in [('random',z[:,q]),('ordered',z[:,q+2]),('ordered-random',new),('old-new',x[:,q+2]-z[:,q+2]),('interaction',old-new)]:
            t=np.bincount(y[mask],100*v[mask],minlength=25);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(name,lab,'%.6f [%.6f %.6f] positive %d'%(t.sum()/N.sum(),*ci,(t>0).sum()))
