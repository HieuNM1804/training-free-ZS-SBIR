from pathlib import Path
import hashlib,csv,numpy as np
rows=[['split','method','mAP','P200','vsXY','lo','hi','vs376','fixed','broke','enter','exit','improved','declined']]
for k in (0,1):
 z=np.load(f'p797{k}.npz');b=np.load(f'../P784/p789{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p797.py').read_bytes()).hexdigest();assert all(np.array_equal(z[a],b[a])for a in ('y','src','ids','proof'));err=abs(z['ap'][:,:2]-b['ap'][:,:2]).max();print(k,'err',err,z['checks'].max(0));assert err<1e-5 and z['checks'].max()<2e-5
 v=z['ap'].astype(float)*100;h=z['p'].astype(float)*100;y=z['y'].repeat(2);n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(40));idx=np.random.default_rng(42).integers(n,size=(10000,n));assert len(v)==[1000,840][k]
 for i,name in enumerate(['DD','P376','XY','Y','X','outside','CLS']):
  d=v[:,i]-v[:,2];g=d.reshape(n,40).mean(1);s=[0]*4
  if i in (1,3,4):
   events=z['detail'][:,[1,3,4].index(i)];s=events.sum(0).tolist();assert np.allclose((h[:,i]-h[:,2])*2,events[:,2]-events[:,3],atol=2e-5)
  row=[k+1,name,v[:,i].mean(),h[:,i].mean(),d.mean(),*np.percentile(g[idx].mean(1),[2.5,97.5]),(v[:,i]-v[:,1]).mean(),*s,int((d>0).sum()),int((d<0).sum())];print(name,np.round(row[2:8],4),s,row[-2:]);rows.append(row)
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
