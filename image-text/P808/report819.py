from pathlib import Path
import numpy as np,hashlib,csv
rows=[['split','pair','name','mean','lo','hi','pct_up','pct_down','gain','loss','n_positive_classes']]
for k in (0,1):
 z=np.load(f'p817{k}.npz');assert z['code']==hashlib.sha256(Path('p817.py').read_bytes()).hexdigest();y=z['y'];n=int(y.max()+1);assert np.array_equal(y,np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));f=z['detail'][:,:16].reshape(-1,2,16).astype(float)*100;g=[]
 def boot(tag,key,x):
  d=x.reshape(n,-1).mean(1);r=[k+1,tag,key,d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),100*(x>0).mean(),100*(x<0).mean(),x.clip(min=0).mean(),x.clip(max=0).mean(),(d>0).sum()];rows.append(r);print(k+1,tag,key,np.round(r[3:],3))
 for j,tag in enumerate(['same','other']):
  v=f[:,j];orig=v[:,[0,15]];assert np.allclose((v[:,[15,0]]-orig).mean(1),0);add=v[:,[4,13]]-orig;remove=v[:,[2,11]]-orig;both=v[:,[6,9]]-orig
  t=dict(add=add,reduce=remove,joint=both,interaction=both-add-remove);g.append(t)
  for key,x in t.items():boot(tag,key,x)
 boot('difference','add',g[0]['add']-g[1]['add'])
with open('symmetric819.csv','w',newline='')as f:csv.writer(f).writerows(rows)
