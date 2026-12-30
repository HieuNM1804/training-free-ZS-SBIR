from pathlib import Path as P
import csv,hashlib,numpy as np
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','metric','mean','low','high','n','up']]
for k in (0,1):
 a=np.load(f'p993{k}.npz');b=np.load(f'../P991/p991{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p993.py') and a['ref']==sha(f'../P991/p991{k}.npz') and all(np.array_equal(a[i],b[i])for i in ('idx','y')) and max(a['err'])==0
 x=a['ap']*100;assert np.array_equal(a['ap'][0],b['ap'][:,1]);v,l,d=x;print(k,'time',a['elapsed'],'peak',a['peak'],'err',a['err'],'n',len(y),len(a['p'][0]))
 def emit(key,t):
  g=np.bincount(y,t,minlength=C);n=np.bincount(y,minlength=C);o=[k+1,key,t.mean(),*np.percentile(g[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),len(t),sum(g>0)];rows.append(o);print(key,np.round(o[2:],5))
 for key,vals in [('P376',v),('equal',l),('order',d),('delta',l-v),('order_delta',d-v),('extra',l-d),('changed_q',100.*(a['q'][0]!=a['q'][1]))]:emit(key,vals)
 for domain in ['q','p']:
  ids=a[domain].astype(int);print(domain,'changed',np.mean(ids[0]!=ids[1]),np.mean(ids[1]!=ids[2]),'most common',[np.bincount(h).max() for h in ids])
with open('effects993.csv','w',newline='')as f:csv.writer(f).writerows(rows)
