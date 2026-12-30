from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','route','case','n','pct','lo','hi','classes_over_half']]
for k in range(2):
 a=np.load(f'p998{k}.npz');b=np.load(f'../P961/p961{k}.npz');y=a['y'];n=a['n'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));q=n>0;assert a['code']==sha('p998.py') and a['ref']==sha(f'../P961/p961{k}.npz') and all(np.array_equal(a[i],b[i])for i in ('idx','y')) and max(a['err'])<1e-5
 v=a['votes'].astype(float);assert (v[:,0]==[-1,1]).all()and(v[:,1]==[1,-1]).all() and n.sum()==len(v)==len(a['pairs']);ids=np.repeat(np.arange(len(y)),n);print('split',k+1,'cost',a['elapsed'],a['peak'],'err',max(a['err']),'covered',sum(q),len(y),'triples',len(v),'mismatch/source/sameclass',a['stats'].sum(0)/len(v));assert (a['stats'][:,0]<=n+1e-6).all()
 def emit(key,sub,d,mask=q):
  B=lambda z:np.bincount(y[mask],weights=z[mask],minlength=C);m=B(d)*100;c=B(np.ones(len(y)));u=m[sel].sum(1);f=c[sel].sum(1);row=[k+1,key,sub,mask.sum(),m.sum()/c.sum(),*np.percentile(u[f>0]/f[f>0],[2.5,97.5]),sum(m>50*c)];rows.append(row);print(key,sub,mask.sum(),np.round(row[4:7],3))
 emit('coverage','any',q,np.ones(len(y),bool));scores=[]
 for j,label in enumerate(['visual','text','native','native_text','native_sketch','native_photo']):
  A=np.stack([np.bincount(ids,weights=(1+h)/2,minlength=len(y))/n.clip(min=1)for h in v[:,j].T]);scores.append(A)
  for tag,d in zip(['C','H','balanced'],[*A,A.mean(0)]):emit(label,tag,d)
 np.savez_compressed(f'audit998{k}.npz',idx=a['idx'],y=y,n=n,accuracy=scores)
with open('effects998.csv','w',newline='')as f:csv.writer(f).writerows(rows)
