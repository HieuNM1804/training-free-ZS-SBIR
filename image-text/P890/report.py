from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','anchor','group','term','mean','lo','hi','wins','nclass']];audit={}
for k in (0,1):
 z=np.load(f'p890{k}.npz');b=np.load(f'../P884/p884{k}.npz');c=np.load(f'../P887/p888{k}.npz');assert all(np.array_equal(z['ids'],x['ids'])for x in (b,c));assert str(z['code'])==sha('p890.py') and str(z['group'])==sha(f'../P887/p888{k}.npz');ids=z['ids'];y=ids//32;w=np.bincount(y);assert (w>=15).all() and len(w)==42-k
 ap=100*z['ap'].mean(1);h=-100*z['loss'].mean(1);err1=abs(z['ap'][:,:,[0,3,4]]-b['ap']).max();err2=abs(np.stack([h[y==j,0].mean(0)for j in range(len(w))])[:,[0,3,4]]+100*c['terms'][:,0,:,1]).max();audit[k]=[float(err1),float(err2),float(max(z['checks']))];assert max(audit[k])<.00002,audit
 i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[i].sum(1)
 for j,anchor in enumerate(['N50','N49','F49']):
  for n,v in [('AP',ap),('high',h[:,j]),('low',ap-h[:,j]),('high-low',2*h[:,j]-ap)]:
   u,a,d,f=v[:,:4].T
   for t,x in [('joint',f-u),('order',(a-u+f-d)/2),('mass',(d-u+f-a)/2),('order-mass',a-d)]:
    z0=np.bincount(y,weights=x);ci=np.percentile(z0[i].sum(1)/den,[2.5,97.5]);rows.append([k,anchor,n,t,x.mean(),*ci,(z0>0).sum(),len(w)])
    if j==0 or n=='high-low':print(k,anchor,n,t,np.round(rows[-1][4:7],4))
print(audit)
with open('effects.csv','w',newline='') as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
