# Diagnostics on saved scores only. Never select an anchor by AP.
def diagnose():
 import numpy as np,hashlib,json
 from pathlib import Path
 root=Path('/content/fp80_b32/patchstudy');rows=[]
 for j in '12':
  paths=[root/f'profile49_{j}.npz',root/f'sources_{j}.npy']
  for path in paths: assert hashlib.sha256(path.read_bytes()).hexdigest() in (root/(path.stem[:-2]+'.log')).read_text()
  z=np.load(paths[0]);sig=np.load(paths[1],mmap_mode='r');ap=z['ap'].astype(float);n=len(ap);ix=np.arange(n)[:,None];u,y=np.unique(z['y'],return_inverse=True);y=y.ravel()
  k=12;ids=np.argsort(-z['x'][:,2],1,kind='stable')[:,:k];a,b=np.triu_indices(k,1)
  r=np.sqrt(sig[ix,:,ids].astype(float));assert r.shape==(n,k,2,49)
  sims=[]
  for first in range(0,n,512):
   sub=slice(first,first+512);keep=(np.arange(49)!=ids[sub,a,None])&(np.arange(49)!=ids[sub,b,None]);x=r[sub,a]*keep[:,:,None];v=r[sub,b]*keep[:,:,None]
   sims.append((x*v).sum(3)/np.sqrt((x*x).sum(3)*(v*v).sum(3)))
  co=np.concatenate(sims);assert np.isfinite(co).all() and co.max()<1.00001
  # Compare with the two nearest FP descriptors and the exact uniform pair expectation.
  pairs={'mass':co[:,:,0].argmax(1),'att':co[:,:,1].argmax(1),'cos':np.zeros(n,dtype=int)}
  s=ap[ix,ids+1];fp=ap[:,0];m=np.maximum(np.maximum(s[:,a],s[:,b]),fp[:,None]);t=(s[:,a]+s[:,b])*.5
  cols={key:(t[ix[:,0],idx],m[ix[:,0],idx]) for key,idx in pairs.items()}
  cols['random']=(t.mean(1),m.mean(1));assert np.allclose(t.mean(1),s.mean(1)) and np.allclose(m.max(1),np.maximum(s.max(1),fp))
  w=np.random.default_rng(42).multinomial(len(u),np.ones(len(u))/len(u),10000);den=w@np.bincount(y)
  for key,(avg,best) in cols.items():
   d=best-cols['cos'][1];ci=np.quantile(w@np.bincount(y,weights=d)/den,[.025,.975]);rows.append([j,key,n,fp.mean(),avg.mean(),best.mean(),d.mean(),*ci,(best-fp)[fp<50].sum()/n,m.max(1).mean()])
 print('BP49',json.dumps(rows))
diagnose()
