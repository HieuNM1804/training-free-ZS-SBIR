from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'slot_support-plan.md')=='25c3a7550dde2e1a5c3c168869e41e087777096174ed625e34248b880ff8a982'
r=np.load(d/'native_support.npz');f=np.load(d/'slot_support.npz');b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
assert f['ref']==sha(d/'native_support.npz') and f['ev']==r['ev'] and f['ids']==r['ids']
assert f['code']==sha(p.with_name('slot_support.py')) and f['err']<1.e-5
g=r['g'];s=r['s'];y=g[s];v=f['score'];keep=f['keep'];known=f['known']
np.testing.assert_array_equal(y,b['class_id']);assert len(known)==601 and len(v)==32875
ids=known[known>=0];assert len(np.unique(ids))==355
np.testing.assert_array_equal(keep,(1+(v[:,None]>=v[ids]).sum(1))/(1+len(ids))>.05)
x=f['x'].astype(float)
assert np.isfinite(x).all() and x.shape==(14179,3)
print(f['code'],sha(d/'slot_support.npz'),f['gpu'],'text error',f['err'])
print('size, known kept, AUC',keep.sum(),keep[ids].sum(),(rankdata(v)[ids].mean()-(len(ids)+1)*.5)/(len(v)-len(ids)))
print('AP/P100/ties',x.mean(0)*100)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,z,m=y>=0):
    t=np.bincount(y[m],z[m],minlength=25);n=np.bincount(y[m],minlength=25)
    num=boot@t;den=boot@n;sel=den>0
    a=100*t.sum()/n.sum();lo,hi=np.quantile(100*num[sel]/den[sel],[.025,.975])
    print(key,'%.5f [%.5f, %.5f] %d/%d'%(a,lo,hi,sum(t>0),sum(n>0)))
    return a,lo
q=x[:,0];w=r['W'][:,0];base=b['product'][:,0]
stat('vs B1',q-r['B'][:,0]);stat('vs W0',q-w)
a,l=stat('vs product',q-base)
_,n=stat('vs N',q-r['N'][:,0])
stat('vs D',q-np.load(d/'role_prior.npz')['D'][:,0])
sk=np.bincount(601*y+r['Wqt'],minlength=601*25).reshape(25,601)
ph=np.bincount(601*g+r['Wgt'],minlength=601*25).reshape(25,601)
m=(sk.argmax(1)==ph.argmax(1))[y];assert m.sum()==9681
for mask in [m,~m]:
    print('matched counts',mask.sum(),100*q[mask].mean())
    stat('vs W0',q-w,mask);stat('vs product',q-base,mask)
print('passed',bool(a>=1.5 and min(l,n)>0))
