"""Test the domain axis against a paired redraw margin split over gallery rows."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=np.load(d/'axis.npz');r=np.load(d/'reciprocal.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert v['code']==sha(here.with_name('axis.py')) and all(v[k]==r[k] for k in ['sketch','photo'])
i,j,s,y=r['pairs'].T;w=1/z['peer_count'][i].astype(float)
assert v['err']<1e-6;print('max error',v['err'])
x=v['values'];loss=np.load(d/'tail.npz')['values'][...,1];domain=v['domain'].mean(1)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
h=(loss[j]-loss[i])[:,::-1,::-1];weight=np.bincount(y,w*abs(h).mean((1,2)))
def ci(v,den):
    return ' '.join(f'{x:.7f}' for x in [v.sum()/den.sum(),*np.quantile((boot@v)/(boot@den),[.025,.975])])
def avg(m):return np.bincount(y,w*(m*h).mean((1,2)))
for k in range(23):
    val=x[i,:,:,k]-x[j,:,:,k];a=avg(val[...,0]);b=avg(val[...,1]);
    print(k,'AUC',f'{domain[:,k,0].mean():.6f}','full',ci(a,weight),'axis',ci(b,weight))
    if k==22:
        print('domain',ci(domain[:,k,0],np.ones(25)),'axis cos',ci(domain[:,k,2],np.ones(25)))
        print('axis share',ci(b,a),'abs share',ci(avg(np.sign(h)*abs(val[...,1])),avg(np.sign(h)*abs(val[...,0]))))
    if k in (19,20,21,22):print('step',ci(a-prev,weight))
    prev=a
assert sha(d/'axis.npz')=='cffb1802a998be12795916280ce1d6ac286605a4c5b701d13787eb3b974b3024'
support=np.load(d.parent/'ext1-visual-error-audit/results/support.npz')['sketch']
mat=np.load(d/'disjoint.npz')['values'];sketch_margin=(mat[...,1]-mat[...,2]).mean((1,2))
height=(np.load(d/'tail.npz')['values'][...,0]-mat[...,2]).mean((1,2))
assert abs(x[...,22,0].mean((1,2))-sketch_margin).max()<1e-6
k=support[i,0]==support[j,0];side=np.sign(support[i,1]-support[j,1]);assert k.sum()==2225
for name,obs in [('flat margin',sketch_margin),('flat height',height),('flat loss',loss.mean((1,2)))]:
    print(name,ci(np.bincount(y[k],side[k]*(obs[i]-obs[j])[k]),np.bincount(y[k])))
