import numpy as np,csv,hashlib
from pathlib import Path
rows=[['split','pair','effect','mean','lo','hi','positive_classes','min_drop','max_drop']]
for k in (0,1):
 z=np.load(f'p817{k}.npz');assert z['code']==hashlib.sha256(Path('p817.py').read_bytes()).hexdigest();y=z['y'];n=int(y.max()+1);assert np.array_equal(y,np.arange(n).repeat(20));f=z['fap'].reshape(-1,2,2,16).astype(float)*100;idx=np.random.default_rng(42).integers(n,size=(10000,n));sets=[]
 def est(tag,name,v):
  x=v.reshape(n,-1).mean(1);l=(x.sum()-x)/(n-1);r=[k+1,tag,name,x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5]),(x>0).sum(),l.min(),l.max()];rows.append(r);print(k+1,tag,name,np.round(r[3:],3))
 for j,tag in enumerate(['same','other']):
  v=f[:,j];d=v[:,:,15]-v[:,:,0];h=d[:,::-1];keep=h!=0;weak=np.where(h>0,0,15);add=np.where(h>0,4,2);reduce=6^add
  ap=lambda m:np.take_along_axis(v,m[...,None],axis=2)[...,0];effect=lambda m:(ap(weak^m)-ap(weak))*keep
  a,b,u=effect(add),effect(reduce),effect(6);assert np.allclose(effect(15),d*np.sign(h));print('ties',int((~keep).sum()),'of',keep.size)
  t=dict(add=a,reduce=b,difference=a-b,joint=u,interaction=u-a-b,rest=effect(15)-u,baseline=(ap(weak)*keep),ceiling=effect(15));sets.append(t)
  for key,x in t.items():est(tag,key,x)
 for key in ['add','reduce','difference','joint']:est('same-other',key,sets[0][key]-sets[1][key])
with open('direct818.csv','w',newline='')as f:csv.writer(f).writerows(rows)
