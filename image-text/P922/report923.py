from pathlib import Path
import hashlib,numpy as np,csv
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['split','depth','grouping','metric','mean','l95','h95','l_loo','h_loo']]
for i in [0,1]:
 a=np.load(f'p923{i}.npz');b=np.load(f'p922{i}.npz');assert sha('p923.py')==str(a['code']) and sha(f'../P896/p897{i}.npz')==str(a['ref']) and np.allclose(a['R'][::3],b['R']) and np.array_equal(a['D'],b['D']);y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert (np.bincount(y)==40).all()
 for h,(r,j) in enumerate(zip(a['R'],a['J'])):
  n=a['n'][h//3];bank=['DD','N50','Visual'][h%3];d=a['D'][h//3];avg=np.stack([d[y==c].mean(0)for c in range(C)]);ap=avg[:,0]*100;empty=avg[:,1]*100;H,L=r*100/40;p,q=j*100/40
  assert np.allclose(H+L+ap+empty,100) and np.allclose(p+q,ap)
  def emit(name,v):
   ci=np.percentile(v[sel].mean(1),[2.5,97.5]);loo=(v.sum()-v)/(C-1);rows.append([i+1,n,bank,name,v.mean(),*ci,loo.min(),loo.max()])
   if h%3==0 or name=='effect':print(i+1,n,bank,name,np.round([v.mean(),*ci],3))
  z=H-L
  for c,t in [(4,'DD'),(0,'N50'),(3,'N49')]:emit('err'+t,z[:,c]);emit('hit'+t,(p-q)[:,c])
  emit('effect',z[:,0]-z[:,3]);emit('order-mass',z[:,2]-z[:,1])
with open('transfer923.csv','w',newline='')as f:csv.writer(f).writerows(rows)
