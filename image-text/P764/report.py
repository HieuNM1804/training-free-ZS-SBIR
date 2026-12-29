from pathlib import Path
import numpy as np,csv,hashlib,json
names=['DD','P376','dual_sketch','sham','dual_photo','sym'];rows=[['split','condition','mAP','p200','vs','delta','lo','hi','better','worse','avg_top1_prob','change_top1']]
for k in range(2):
 f=np.load('p764s%d.npz'%k);g=np.load('../P630/d630%d.npz'%k);v=f['ap'].astype(float)*100;y=f['y'];a=f['detail'];meta=json.loads(str(f['info']));print(k,meta,'sd error',abs(a[:,0,1:]-a[:,0,1:2]).max());assert str(f['code'])==hashlib.sha256(Path('p764s.py').read_bytes()).hexdigest();assert np.array_equal(y,g['y']) and np.array_equal(f['idx'],g['idx']);er=abs(v[:,:2]-.0-g['scores'][:,0,:2].astype(float)*100);print('replay avg/max',er.mean(0),er.max(0));assert er.mean()<.05 and meta['err']<1e-7
 n=np.bincount(y);assert np.all(n==40);t=np.random.default_rng(42).integers(0,len(n),(10000,len(n)))
 for i,name in enumerate(names):
  j=[0,1,2,3,1,4][i];h=f['p'][:,i];print(k,name,v[:,i].mean(),h.mean()*100,(a[:,1,j]!=a[:,1,1]).mean(),a[:,2,j].mean())
  for z in [0,1,3]:
   d=v[:,i]-v[:,z];b=np.bincount(y,weights=d)/n;row=[k+1,name,v[:,i].mean(),100*h.mean(),names[z],d.mean(),*np.quantile(b[t].mean(1),[.025,.975]),sum(d>0),sum(d<0),a[:,2,j].mean(),(a[:,1,j]!=a[:,1,1]).mean()];rows.append(row)
   if i==2:print(row[4],np.round(row[5:8],4))
with open('results.csv','w',newline='') as s:csv.writer(s).writerows(rows)
