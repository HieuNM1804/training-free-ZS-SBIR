from pathlib import Path as P
import csv,numpy as np,json,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','metric','mean','lo','hi','up','down','classes_up']]
for k in range(2):
 a=np.load(f'p1001{k}.npz');b=np.load(f'../P961/p961{k}.npz');d=np.load(f'../P964/p968{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(a[i],t[i])for i in ('idx','y')for t in (b,d));assert a['code']==sha('p1001.py')and a['ref']==sha(f'../P961/p961{k}.npz')and max(a['err'])<1e-5
 x=a['rows']*100;dd=d['rows'][:,0,1].astype(float)*100;print('cost',k,a['elapsed'],a['peak'],max(a['err']));assert np.max(abs(x[:,:3]-100*b['ap'][:,[2,0,1]].astype(float)))<.001
 def emit(key,v):
  m=np.bincount(y,v,minlength=C);n=np.bincount(y,minlength=C);row=[k+1,key,v.mean(),*np.percentile(m[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),int(sum(v>1e-8)),int(sum(v< -1e-8)),sum(m>0)];rows.append(row);print(k+1,key,np.round(row[2:],4))
 for key,v in zip(['visual','P376','raw','both_orig','sketch_orig','photo_orig','DD'],[*x[:,:6].T,dd]):emit(key,v)
 for j,arm in enumerate(['photo','both','sketch']):
  h=[5,3,4][j];v=x[:,h]-x[:,1];terms=x[:,6+4*j:10+4*j];assert np.max(abs(v-terms.sum(1)))<1e-6;emit(arm+'_vs_P376',v);emit(arm+'_vs_DD',x[:,h]-dd)
  for key,t in zip(['order','weight','turnover','empty'],terms.T):emit(arm+'_'+key,t)
with open('effects1001.csv','w',newline='')as f:csv.writer(f).writerows(rows)
