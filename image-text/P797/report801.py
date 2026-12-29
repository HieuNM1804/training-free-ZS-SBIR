from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','subset','pairs','crossings','component','percent','lo','hi']]
for k in [0,1]:
 f=np.load(f'p801{k}.npz');b=np.load(f'p799{k}.npz');z=np.load(f'p797{k}.npz');assert str(f['code'])==hashlib.sha256(Path('p801.py').read_bytes()).hexdigest();assert all(np.array_equal(f[t],b[t])for t in ['ids','src','proof','y','ap','p']);assert np.array_equal(f['ap'],z['ap'][:,1]);v=f['detail'];y=f['y'];n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(20));assert len(np.unique(f['src']))==20*n and len(np.unique(f['ids']))==40*n
 gap=100*abs(np.diff(f['ap'].reshape(-1,2)).ravel());idx=np.random.default_rng(42).integers(n,size=(10000,n));err=abs(v[:,14]-v[:,17]);print('audit',k+1,f['checks'],err.max(),sum(v[:,15]>0));assert err.max()<1e-5 and max(f['checks'])<2e-5 and np.allclose(v[:,0:4].sum(1),v[:,14],atol=1e-10) and np.allclose(v[:,4]+v[:,5],v[:,3]);assert np.all(v[:,9]<=v[:,5]+1e-9) and np.all(v[:,11]>=v[:,5]-1e-9)
 for label,m in [('all',y>=0),('gap20',gap>=20)]:
  den=np.bincount(y,weights=v[:,14]*m);s=den[idx].sum(1);assert np.all(s>0);print(k+1,label,int(m.sum()),int(v[m,15].sum()),'weight and change',v[m,16].sum(),den.sum())
  assert np.allclose(v[:,:18],np.load(f'p800{k}.npz')['detail'],atol=1e-7) and np.allclose(v[:,18]+v[:,19],v[:,5],atol=1e-6)
  for j,term in enumerate('common local ring fake common_minus_local min_local max_local ring_minus_fake'.split(),18):
   num=np.bincount(y,weights=m*v[:,j]);r=[k+1,label,m.sum(),int(v[m,15].sum()),term,100*num.sum()/den.sum(),*np.percentile(100*num[idx].sum(1)/s,[2.5,97.5])];rows.append(r)
   if True:print(term,np.round(r[5:],3))
with open('results801.csv','w',newline='')as f:csv.writer(f).writerows(rows)
