"""Compare same-source and class-matched witnesses on identical inversion pairs."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'source_excess-plan.md')=='c5aca0ff6b8c69e11508af37cbe21008ca512d3924d7a075f8bf5c89190670b0'
assert sha(d/'source_excess.npz')=='32d2b5b21644af6310762bc87c812d8386bc89ca7623fdc66563b30266591734'
r=np.load(d/'source_excess.npz');x=r['x'].astype(float)
assert r['code']==sha(here.with_name('source_excess.py')) and r['bl']==sha(here.with_name('ref_bilinear.py'))
prev=np.load(d/'reloss.npz');assert r['ref']==sha(d/'reloss.npz') and r['cache']==prev['cache']
assert x.shape==(2,2,14179,2,4,3) and (x>=0).all() and (x[:,:,:,0]>=x[:,:,:,1]).all()
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def boot(v):return 100*(W@np.bincount(y,weights=v))/(W@np.bincount(y))
def show(key,t):print(key,'%.5f [%.5f, %.5f]'%(t[0],*np.quantile(t[1:],[.025,.975])))
old=prev['x'].astype(float)[:,1:]
for j,bit in enumerate([1,2,4,7]):
    err=abs(x[:,:,:,0,j,:2].sum(-1)-old[...,[v for v in range(8,16) if not v&bit]].sum(-1)).max()
    print('bit',bit,'max error',err);assert err<2e-7
    for k in [0,1]:
        a=x[:,:,:,k,j,:];h=a.mean(0);v=h[0]-h[1];print('all' if not k else 'non-source')
        show('g S-C',boot(h[0,:,1]-h[0,:,2]));show('A S-C',boot(h[1,:,1]-h[1,:,2]))
        show('gain S',boot(v[:,0]+v[:,1]));show('gain C',boot(v[:,0]+v[:,2]))
        show('interaction',boot(v[:,1]-v[:,2]));print('seeds',np.round(100*(a[:,0]-a[:,1]).mean(1)@np.array([0,1,-1]),6))
        if bit==7:
            for i,name in enumerate(['both','S only','C only']):
                show('cost g '+name,boot(h[0,:,i]));show('gain '+name,boot(v[:,i]))
        # Exploratory control. A common proportional reduction can produce
        # a strictly positive interaction when the starting costs differ.
        for cols,tag in [([0,1],'all'),([1],'exclusive')]:
            idx=[0,2] if len(cols)==2 else [2]
            gs=boot(h[0][:,cols].sum(1));gc=boot(h[0][:,idx].sum(1))
            ds=boot(v[:,cols].sum(1));dc=boot(v[:,idx].sum(1))
            rs=ds/gs;rc=dc/gc
            assert (gs>0).all() and (gc>0).all()
            show(tag+' S fraction %',100*rs);show(tag+' C fraction %',100*rc)
            show(tag+' diff pp',100*(rs-rc))
            show(tag+' residual',ds-gs*rc)
            if k==0 and bit==7:
                G=[np.bincount(y,weights=t[:,cols].sum(1)) for t in (h[0],v)]
                H=[np.bincount(y,weights=t[:,idx].sum(1)) for t in (h[0],v)]
                assert min(G[0].min(),H[0].min())>0
                gap=100*(G[1]/G[0]-H[1]/H[0]);show(tag+' class macro pp',W@gap/25)
                show(tag+' per class residual',100*(W@(G[1]-G[0]*H[1]/H[0]))/(W@np.bincount(y)))
                print('positive rates',int((gap>0).sum()))
