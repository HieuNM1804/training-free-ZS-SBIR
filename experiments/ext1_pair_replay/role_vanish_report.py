"""Paired transitions at rank 200. Conditional estimates describe selected failures."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_vanish-plan.md')=='02f99ed7150aca035ea0989163da788177d7da25856aab031bc8bc2571c69233'
f=np.load(d/'role_vanish.npz');r=np.load(d/'native_support.npz');e=np.load(d/'role_metricshift.npz')
assert f['code']==sha(p.with_name('role_vanish.py')) and f['rm']==e['rm'] and f['ref']==sha(d/'native_support.npz')
y=r['g'][r['s']];n=np.bincount(y);a=f['a'];assert a.shape==(5,14179,4)
def group(z):return np.bincount(y,weights=z,minlength=25)
print(f['gpu'],sha(d/'role_vanish.npz'))
for i,k in enumerate((3,5,4)):
 for j,b in [(0,3),(1,2)]:assert np.max(abs((group(a[i,:,j]/(200 if j==0 else 1))-e['sums'][k,:,b])/n))<1e-6
h,v,rk,eq=a.transpose(2,0,1);lost=(h[0]>0)&(h[1]==0);gain=(h[0]==0)&(h[1]>0)
allap=np.load(d/'role_rgb_api.npz')['x'][1,:,0]-np.load(d/'support_split.npz')['union'][:,0];delta=v[1]-v[0]
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,z,m=True):
 t=group(z);den=w@group(np.ones(len(y))*m);u=100*(w@t)[den>0]/den[den>0];print(name,'%.4f [%.4f,%.4f]'%(u[0],*np.quantile(u[1:],[.025,.975])))
for name,m in [('lost',lost),('gain',gain),('both',(h[0]>0)&(h[1]>0)),('empty',(h[0]==0)&(h[1]==0))]:
 print(name,m.sum(),sum(group(m)>0));show('share',m);show('all',m*allap);show('200',m*delta)
print('U hits quartiles',np.quantile(h[0,lost],[.25,.5,.75]));show('>=20',lost&(h[0]>=20),lost)
for k,b in zip(('U','z','h','N','D'),h):show(k+' nonempty among lost',lost&(b>0),lost)
print('raw disagreement',((h==0)!=(rk>=200)).sum(1))
