# Post-hoc coverage diagnostic. Label-free candidate pools, labeled AP oracle.
def budget():
 from pathlib import Path
 import numpy as np,hashlib,json,math
 root=Path('/content/fp80_b32/patchstudy');rows=[]
 for j in '12':
  path=root/f'profile49_{j}.npz';assert hashlib.sha256(path.read_bytes()).hexdigest() in (root/'profile49.log').read_text()
  z=np.load(path);x=z['x'];p=z['ap'][:,1:].astype(float);fp=z['ap'][:,0].astype(float);n=len(fp);ix=np.arange(n)[:,None]
  y,cl=np.unique(z['y'],return_inverse=True);k=len(y);cl=cl.ravel();w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=w@np.bincount(cl)
  gain=np.maximum(p-fp[:,None],0);sg=np.sort(gain,1)
  for size in [5,12]:
   ids=[np.argsort(-x[:,i],1,kind='stable')[:,:size] for i in [0,2]]
   weights=np.array([math.comb(k,size-1)/math.comb(49,size) for k in range(49)])
   assert np.isclose(weights.sum(),1)
   choices={'att':gain[ix,ids[0]].max(1),'cos':gain[ix,ids[1]].max(1),'random':sg@weights}
   for label,g in choices.items():
    d=g-choices['att'];ci=np.quantile(w@np.bincount(cl,weights=d)/den,[.025,.975]);assert np.all(g<sg[:,-1]+1e-6)
    rows.append([j,size,label,n,fp.mean(),g.mean(),fp.mean()+g.mean(),g.sum()/sg[:,-1].sum(),g[fp<50].sum()/n,d.mean(),*ci])
 print('POOL49',json.dumps(rows))
budget()
