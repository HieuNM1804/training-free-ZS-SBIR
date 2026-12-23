from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_controls-plan.md')=='20676df19f9febfa39eb755012b849463691c5f18fc80b1a67dfad695c45cfa0'
r=np.load(d/'native_support.npz');f=np.load(d/'role_prior.npz');a=np.load(d/'role_controls.npz')
assert a['ref']==sha(d/'role_prior.npz') and a['code']==sha(p.with_name('role_controls.py')) and a['err']<1.e-6
np.testing.assert_allclose(a['D'][:,:2],f['D'][:,:2],rtol=0,atol=1.e-6)
print(a['code'],a['gpu'],sha(d/'role_controls.npz'),'prior error',a['err'])
s=r['s'];g=r['g'];y=g[s];n=np.bincount(g);mask=f['overlap']>=0;n0=mask.sum()
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(z):
    t=np.bincount(y,z);dist=100*(W@t)/(W@np.bincount(y));lo,hi=np.quantile(dist,[.025,.975])
    print('%.6f [%.6f, %.6f] %d/25'%(100*z.mean(),lo,hi,(t>0).sum()))
    return dist
contrasts=[]
for k in 'DMLBS':
    x=a[k];logp=a[k+'log'];q=a[k+'q'];v=a[k+'g'];width=len(logp)
    assert (x[:,0]+4e-7>=x[:,2]).all() and (x[:,0]<=x[:,3]+4e-7).all()
    print(k,'mAP, P100, low, high',np.round(100*x.mean(0),6),'prior sort MAE',abs(np.sort(logp)-np.sort(a['Dlog'])).mean())
    freq=np.bincount(g*width+v,minlength=25*width).reshape(25,width);hit=freq[y,q]
    print('same/cross %',round(100*(hit/n[y]).mean(),5),round(100*((freq.sum(0)[q]-hit)/(len(g)-n[y])).mean(),5),'AUC',round((rankdata(logp)[mask].mean()-(n0+1)*.5)/(width-n0),6))
    if k!='D':
        print('D minus',k,end=' ');contrasts.append(stat(a['D'][:,0]-x[:,0]))
print('min contrast bootstrap',np.quantile(np.min(contrasts,axis=0),[.025,.975]))
for k in ['B','W','N']:
    print('D vs',k,end=' ');stat(a['D'][:,0]-r[k][:,0])
product=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')['product']
print('D vs product',end=' ');stat(a['D'][:,0]-product[:,0])
print('D P100 vs product',end=' ');stat(a['D'][:,1]-product[:,1])
