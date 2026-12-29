from pathlib import Path
import hashlib,csv,numpy as np,sys
name=sys.argv[1] if len(sys.argv)>1 else 'p799';rows=[['split','group','pairs','term','mean','lo','hi']]
for k in [0,1]:
 f=np.load(f'{name}{k}.npz');p=np.load(f'p797{k}.npz');assert str(f['code'])==hashlib.sha256(Path(name+'.py').read_bytes()).hexdigest();assert all(np.array_equal(f[q],p[q])for q in ['src','ids','y','proof']);err=abs(f['ap']-p['ap'][:,1]);print('replay',k,err.max(),f['checks']);assert err.max()<1e-5 and max(f['checks'])<2e-5
 y=f['y'];n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(20)) and len(np.unique(f['src']))==n*20;idx=np.random.default_rng(42).integers(n,size=(10000,n));v=f['detail'];assert np.isfinite(v).all();assert np.allclose(v[:,0:4].sum(1),1) and np.allclose(v[:,4]+v[:,5],v[:,3]);assert np.all(v[:,9]<=v[:,5]+1e-8) and np.all(v[:,5]<=v[:,11]+1e-8)
 gap=100*abs(np.diff(f['ap'].reshape(-1,2)).ravel());v=np.c_[v,(v[:,12]<0)&(v[:,13]>0),v[:,5]-v[:,4]]
 for tag,m in [('all',y>=0),('gap20',gap>=20)]:
  d=np.bincount(y,weights=m)[idx].sum(1)
  for j,label in enumerate('CLS MLP beta attention_total routing value min_route mean_route max_route min_value mean_value max_value min_diff max_diff distance2 reversible same_diff'.split()):
   a=v[:,j];b=np.bincount(y,weights=a*m)[idx].sum(1);row=[k+1,tag,m.sum(),label,a[m].mean(),*np.percentile(b[d>0]/d[d>0],[2.5,97.5])];rows.append(row)
   if tag=='all' or j in [0,1,4,5,12,15]:print(k+1,tag,m.sum(),label,np.round(row[4:],5))
with open('results799.csv','w',newline='')as f:csv.writer(f).writerows(rows)
