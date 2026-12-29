from pathlib import Path
import numpy as np,hashlib,csv
out=[['split','mode','term','pct','lo','hi']]
for k in (0,1):
 f=np.load(f'p803{k}.npz');base=np.load(f'p800{k}.npz');v=f['detail'];assert str(f['code'])==hashlib.sha256(Path('p803.py').read_bytes()).hexdigest();assert all(np.array_equal(f[x],base[x])for x in ['ids','src','y','ap','proof','p']);assert np.allclose(v[:,:4],base['detail'][:,[14,5,15,17]]) and max(f['checks'])<1e-5
 y=f['y'];n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));den=np.bincount(y,weights=v[:,1]);w=den[idx].sum(1);assert w.min()>0
 for j,mode in enumerate(['secant','endpoint']):
  a=v[:,4:].reshape(-1,2,23)[:,j];assert np.allclose(a.sum(1),v[:,1],atol=1.e-6);b=a[:,17:].sum(1);e=a[:,:17].sum(1);assert abs((b+e-v[:,1])).max()<1e-6
  terms=['input']+[f'{t}{l}'for l in range(1,12)for t in ['att','mlp']]+['early','late','diff']
  for term,x in zip(terms,[*a.T,e,b,b-e]):
   r=np.bincount(y,weights=x);row=[k+1,mode,term,100*r.sum()/den.sum(),*np.percentile(100*r[idx].sum(1)/w,[2.5,97.5])];out.append(row)
   if term in ['late','diff','att11','mlp11','mlp10']:print(k+1,mode,term,np.round(row[3:],3))
with open('results803.csv','w',newline='')as h:csv.writer(h).writerows(out)
