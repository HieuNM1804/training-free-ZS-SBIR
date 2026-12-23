from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_priorlead.npz')=='1148072dedd70bacaca5f8940660b7a52356c4f847c26d0f4647699be3688370'
r=np.load(d/'native_support.npz');y=r['g'][r['s']];n=np.bincount(y)
f=np.load(d/'role_priorlead.npz');a=f['a'];assert a.shape==(5,len(y),3)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,x):
 b=np.bincount(y,x,minlength=25);u=100*(w@b)/(w@n);print(k,'%.5f [%.5f,%.5f]'%(u[0],*np.quantile(u[1:],[.025,.975])),(b>0).sum())
for tag,V in [('AP200',a[:,:,1]),('AP',a[:,:,2]),('P200',a[:,:,0]/200),('miss',(a[:,:,0]==0).astype(float))]:
 print(tag);o,l,h,z,_=V
 for k,x in [('L-first',l-o),('L-last',z-h),('H-first',h-o),('H-last',z-l),('interaction',z-h-l+o),('L-first-pool',np.minimum(l-o,0)),('L-last-pool',np.minimum(z-h,0))]:show(k,x)
