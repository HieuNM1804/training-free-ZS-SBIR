from pathlib import Path
import csv,numpy as np,hashlib
rows=[['label','type','n','base','new','d','level','order','order_low','order_high','constant_shift','single0','single1','ties0','ties1','delta_order_level_lower','delta_order_level_upper']]
for k in (0,1):
 z=np.load(f'p808c{k}.npz');p=np.load(f'../P805/p806{k}.npz');assert z['code']==hashlib.sha256(Path('p808c.py').read_bytes()).hexdigest();assert np.array_equal(p['idx'],z['idx']);c=z['classes'].tolist();Y=z['y'][z['j']];rng=np.random.default_rng(42);print(k,'error',z['err'].max())
 for i,w in enumerate(('harp','snail','helicopter')):
  if w not in c:continue
  mask=Y==c.index(w);a=z['ap'][mask].astype(float)*100;n=len(a);ix=rng.integers(0,n,size=(10000,n));print(w,n,'qmean',z['q'][mask].mean(),'original maximum deviation',abs(p['ap'][z['j'][mask],0]*100-a[:,20]).max());v=a[:,:20].reshape(n,4,5);print('replay',abs(v[:,:,:2]-np.stack([np.repeat(a[:,20:21],4,1),a[:,21:25]],-1)).max())
  for j,label in enumerate(['period','generic','comma','long']):
   b,r,h,t,d=v[:,j,:].T;L=(h-b+r-t)/2;R=(t-b+r-h)/2;assert np.allclose(L+R,r-b);ci=lambda x:np.percentile(x[ix].mean(1),[2.5,97.5]);row=[w,label,n,b.mean(),r.mean(),(r-b).mean(),L.mean(),R.mean(),*ci(R),(d-b).mean(),a[:,25].mean(),a[:,26+j].mean(),z['ties'][i,0],z['ties'][i,j+1],*ci(R-L)];rows.append(row);print(label,np.round(row[3:],4))
with open('factorial.csv','w',newline='')as f:csv.writer(f).writerows(rows)

