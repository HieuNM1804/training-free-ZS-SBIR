from pathlib import Path
import numpy as np,hashlib,csv,sys
out=[['split','group','pairs','n','stat','query','lo','hi','pair']]
for k in (0,1):
 f=np.load(f'p796b{k}.npz');z=np.load(f'../P784/p785{k}.npz');assert str(f['code'])==hashlib.sha256(Path('p796b.py').read_bytes()).hexdigest();assert all(np.array_equal(f[s],z[s])for s in ['ids','src','proof','y']);er=abs(f['ap']-z['ap']);print('audit',k,er.mean(),er.max(),f['checks'].max(0));assert f['checks'].max()<2e-5 and er.max()<1e-5
 y=f['y'].repeat(2);n=len(np.unique(y));idx=np.random.default_rng(42).integers(n,size=(10000,n));d=f['detail'].astype(float);old=np.load(f'p793{k}.npz')['detail'];assert np.array_equal(d[:,:,0],old[:,[0,4],0]);assert np.max(d[:,:,5])==0;partial=(z['ap']<.5)&(z['p']>0)
 for h,name in [(0,'close'),(0,'partial'),(1,'unique')]:
  a=d[:,h];m=(a[:,0]>0)&(partial if name=='partial' else True);den=np.bincount(y,weights=m);w=den[idx].sum(1);x=a[:,1:]
  for j,what in enumerate('majority permuted mean logit shiftError vsMean vsPermuted'.split()):
   q=x[:,j]/a[:,0].clip(1);u=np.bincount(y,weights=m*q)[idx].sum(1);row=[k+1,name,a[m,0].sum(),m.sum(),what,100*q[m].mean(),*np.percentile(100*u[w>0]/w[w>0],[2.5,97.5]),100*x[m,j].sum()/a[m,0].sum()];out.append(row)
   if name in ('close','unique') or (j in (0,3) and name=='partial'):print(k+1,name,m.sum(),what,np.round(row[5:],3))
with open('results796.csv','w',newline='')as fp:csv.writer(fp).writerows(out)
