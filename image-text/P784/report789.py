from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','group','method','n','mAP','P200','delta376','lo','hi','vsDD','gain_all','improve','decline']]
for k in (0,1):
 z=np.load(f'p789{k}.npz');p=np.load(f'p785{k}.npz');r=np.load(f'../P767/p767{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p789.py').read_bytes()).hexdigest();assert all(np.array_equal(z[key],p[key])for key in ['y','ids','src','proof']);err=np.abs(z['ap'][:,:2]-r['ap'][:,:2]);print(k,len(z['ap']),err.max(),max(z['checks']));assert err.max()<1e-6 and max(z['checks'])<1e-5
 v=z['ap'].astype(float)*100;y=p['y'].repeat(2);idx=np.random.default_rng(42).integers(0,len(np.unique(y)),(10000,len(np.unique(y))));hit=p['p']>0;partial=hit&(p['ap']<.5)
 for group,m in [('all',y>=0),('partial',partial),('good',hit&~partial),('zero',~hit),('other',~partial)]:
  for j,label in enumerate(['DD','P376','max','remainder']):
   delta=v[:,j]-v[:,1];den=np.bincount(y,weights=m)[idx].sum(1);num=np.bincount(y,weights=m*delta)[idx].sum(1);row=[k+1,group,label,m.sum(),v[m,j].mean(),100*z['p'][m,j].mean(),delta[m].mean(),*np.percentile(num[den>0]/den[den>0],[2.5,97.5]),(v[m,j]-v[m,0]).mean(),(delta*m).mean(),sum(delta[m]>0),sum(delta[m]<0)];out.append(row)
   if group=='all' or j==2:print(k+1,group,label,np.round(row[3:],4))
with open('results789.csv','w',newline='')as f:csv.writer(f).writerows(out)
