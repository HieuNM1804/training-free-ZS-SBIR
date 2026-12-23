"""Crossover probes only. Never returns retrieval scores."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_swap-plan.md')=='3fce0964949e6b6427ce7c1a4cd1fbc64afef946e21968a539fa9c5cf6c17e7d'
f=np.load(d/'refine_swap.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('refine_swap.py')) and f['ref']==sha(d/'native_support.npz')
assert f['scale']==sha(d/'refine_scale.npz') and f['err']<1e-11
g=r['g'];y=g[r['s']];w=f['weight'];c=f['cnt'].astype(int);peak=f['peak']
i,j=f['idx'].T;cl=g[i];stable=f['stable'];H=np.load(d/'refine_scale.npz')['H'].astype(float)
assert len(w)==8111 and sum(w)==5287 and c.shape==(8111,4,3) and abs(H[i]-H[j]).max()<.01
assert (cl==g[j]).all() and (r['Wgt'][i]==r['Wgt'][j]).all() and (r['Ngt'][i]==r['Ngt'][j]).all()
np.testing.assert_allclose(peak,np.load(d/'refine_ambiguity.npz')['top'],atol=1e-6,rtol=0)
np.testing.assert_array_equal(f['lower'],peak[i]<=peak[j])
np.testing.assert_array_equal(c[:,:2,0].sum(1),np.bincount(y)[cl])
np.testing.assert_array_equal(c[:,1::2,0].sum(1),np.bincount(r['Wqt'],minlength=601)[r['Wgt'][i]])
assert (c[:,:,0].sum(1)==len(y)).all() and (np.abs(c[:,:,1:])<=c[:,:,:1]).all()
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(f['gpu'],f['code'],sha(d/'refine_swap.npz'),'error',f['err'])
print('unchanged top both',np.average(stable,weights=w),'top diff',np.average(abs(peak[i]-peak[j]),weights=w))
def show(tag,C,mask):
    n,a,b=C.T
    mask=mask&(n>0)
    den=np.bincount(cl[mask],w[mask],minlength=25)
    wt=B@den;ok=wt>0
    def stat(v):
        t=np.bincount(cl[mask],w[mask]*v[mask]/n[mask],minlength=25)
        lo,hi=np.quantile(100*(B[ok]@t)/wt[ok],[.025,.975])
        return 100*t.sum()/den.sum(),lo,hi,sum(t>0)
    A=stat(a);D=stat(b);X=stat((a-b)/2);R=stat((a+b)/2)
    print(tag,'pairs',den.sum(),'n classes',sum(den>0),'percent role observations',round(100*np.average(n,weights=w)/len(y),5))
    for name,r0 in [('before',A),('after',D),('assigned to peak',X),('residual',R)]:
        print(name,'%+.5f [%.5f, %.5f] %d'%r0)
    return A[1]>0 and D[2]<0
for tag,mask in [('all',w>0),('stable',stable)]:
    print(tag)
    P=show('positive',c[:,:2].sum(1),mask);N=show('negative',c[:,2:].sum(1),mask)
    print('reversal P/N',P,N)
for k,name in enumerate(['positive unlike','positive equal','negative unlike','negative equal']):
    show(name,c[:,k],w>0)
