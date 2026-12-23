"""Test the prior-preserving word partition against identity and same-size cycle."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_coarse-plan.md')=='5a3079d132cabee206ef89d735c6528a878dbe6a31e53767123ba6bd5e94ec74'
f=np.load(d/'role_coarse.npz');b=np.load(d/'role_metricshift.npz');r=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('role_coarse.py')) and all(np.array_equal(f[k],b[k]) for k in ('ev','ref','rm','n'))
X=f['records'];E=f['E'];n=f['n'];y=r['g'][r['s']];assert X.shape==(3,14179,4) and f['err'].max()<1e-6 and f['res'].max()<1e-7
j=E[0,(E[0]==E[1])&(E[0]>=0)];h=np.random.default_rng(42).permutation(len(j));np.testing.assert_array_equal(f['order'][h],j[np.roll(h,1)])
assert len(np.unique(j))==len(j) and min(j)>=601 and max(j)<33121
S=np.stack([X[:,y==l].sum(1) for l in range(25)],1);np.testing.assert_allclose(S,f['sums']);np.testing.assert_allclose(S[0],b['sums'][5],rtol=0,atol=1e-5)
v=np.load(d/'role_vanish.npz')['a'];lost=(v[0,:,0]>0)&(v[1,:,0]==0);assert lost.sum()==470
print(f['gpu'],sha(d/'role_coarse.npz'),len(j),max(f['err']),max(f['res']))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for tag,x in zip(f['tags'],X): print(tag,100*x.mean(0),'empty',sum(x[:,3]==0),'lost restored',sum(lost&(x[:,3]>0)))
for i in (0,2):
 for k,key in enumerate(('all','P100','AP200','P200')):
  t=S[1,:,k]-S[i,:,k];a=100*(w@t)/(w@n);print(f['tags'][i],key,'%.5f [%.5f,%.5f]'%(a[0],*np.quantile(a[1:],[.025,.975])),sum(t>0))
