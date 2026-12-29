from pathlib import Path
import hashlib,csv,numpy as np
rows=[['split','method','mAP','P200','vs376','lo','hi','vsDD','fixed','broke','enter','exit','improved','declined']]
for k in (0,1):
 z=np.load(f'p802{k}.npz');b=np.load(f'../P784/p789{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p802.py').read_bytes()).hexdigest();assert all(np.array_equal(z[a],b[a])for a in ('y','src','ids','proof'));err=abs(z['ap'][:,:2]-b['ap'][:,:2]).max();print(k,'err',err,z['checks'].max(0));assert err<1e-5 and z['checks'].max()<2e-5
 v=z['ap'].astype(float)*100;h=z['p'].astype(float)*100;y=z['y'].repeat(2);n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(40));idx=np.random.default_rng(42).integers(n,size=(10000,n));assert len(v)==[1000,840][k]
 for i,name in enumerate(['DD','P376','subtract_ring','only_ring','subtract_fake','only_fake','mean']):
  d=v[:,i]-v[:,1];g=d.reshape(n,40).mean(1);s=[0]*4
  if True:
   events=z['detail'][:,i];s=events.sum(0).tolist();assert np.allclose((h[:,i]-h[:,1])*2,events[:,2]-events[:,3],atol=2e-5)
  row=[k+1,name,v[:,i].mean(),h[:,i].mean(),d.mean(),*np.percentile(g[idx].mean(1),[2.5,97.5]),(v[:,i]-v[:,0]).mean(),*s,int((d>0).sum()),int((d<0).sum())];print(name,np.round(row[2:8],4),s,row[-2:]);rows.append(row)
 for a,b in ((2,4),(3,5),(2,0),(2,1)):
  d=(v[:,a]-v[:,b]).reshape(n,40).mean(1);print(a,b,d.mean(),np.percentile(d[idx].mean(1),[2.5,97.5]))
with open('results802.csv','w',newline='')as f:csv.writer(f).writerows(rows)
