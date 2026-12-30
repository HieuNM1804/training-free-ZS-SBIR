from pathlib import Path as P
import hashlib,json,numpy as np,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','test','mean','low','high','nclass_up']];stats=[['ext','arm','domain','n','unique','most_common','collision_pct','mean_length']]
for k in (0,1):
 a=np.load(f'p992b{k}.npz');b=np.load(f'../P991/p991{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p992b.py') and a['ref']==sha(f'../P991/p991{k}.npz') and all(np.array_equal(a[i],b[i])for i in ('idx','y')) and max(a['err'])==0
 x=a['ap']*100;assert np.array_equal(x[[0,3]].T,b['ap'][:,1:3].astype(float)*100);v,l,d,w=x;rad=(v-l+d-w)/2;ang=(v-d+l-w)/2;assert np.max(abs(rad+ang-v+w))<1e-9
 print(k+1,'elapsed',a['elapsed'],'peak',a['peak'],'lens',np.quantile(a['rad'],[0,.5,.99,1],axis=0))
 def emit(key,t,b0=np.ones(len(y))):
  B=lambda t:np.bincount(y,t,minlength=C);m=B(t);n=B(b0);r=[k+1,key,m.sum()/n.sum(),*np.percentile(m[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),sum(m>0)];rows.append(r);print(key,np.round(r[2:],4))
 for j,key in enumerate(['P376','length','direction','both']):
  emit(key,x[j]);
  for domain in ['q','p']:
   ids=a[domain][j].astype(int);cnt=np.bincount(ids,minlength=len(a['rad']));n=len(ids);s=[k+1,key,domain,n,sum(cnt>0),cnt.max(),100*sum(cnt*(cnt-1))/n/(n-1),a['rad'][ids,j%2].mean()];stats.append(s);print(domain,np.round(s[4:],5))
 emit('radial_loss',rad);emit('direction_loss',ang);emit('radial_fraction',rad,v-w);emit('direction_minus_original',d-v)
for label,data in [('effects',rows),('counts',stats)]:
 with open(label+'992.csv','w',newline='')as f:csv.writer(f).writerows(data)
