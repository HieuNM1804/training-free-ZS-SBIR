from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','cut','metric','mean','low','high','loo_min','loo_max']]
for i in [0,1]:
 a=np.load(f'p924b{i}.npz');assert sha('p924b.py')==str(a['code']) and np.max(abs(np.load(f'../P896/p897{i}.npz')['ap'][8][:,[0,1,2,3,5]]-a['D'][0,:,0,:]))<2e-5;y=a['y'];C=len(set(y));assert (np.bincount(y)==40).all() and a['err'].max()<2e-5
 ix=np.random.default_rng(42).integers(C,size=(10000,C))
 for n,R,d in zip(a['n'],a['R'],a['D']):
  def emit(name,x):
   j=(x.sum()-x)/(C-1);r=[i+1,n,name,x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5]),j.min(),j.max()];print(*r[:3],np.round(r[3:6],4));rows.append(r)
  v=R*100/40
  for m,z in zip(['residual','raw','correct'],v[0]):
   u,b,c,w=z.T;emit(m,u-w);emit(m+'_remove_gC',.5*(u-b+c-w));emit(m+'_return_gM',.5*(u-c+b-w));emit(m+'_difference',c-b)
  r=v[:,0,:,0]-v[:,0,:,3];emit('null',r[1]);emit('paired',r[0]-r[1]);emit('total',np.array([(d[y==k,0,3]-d[y==k,0,0]).mean()*100 for k in range(C)]))
with open('effects924.csv','w',newline='')as f:csv.writer(f).writerows(rows)
