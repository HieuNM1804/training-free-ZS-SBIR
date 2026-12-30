from pathlib import Path as P
import numpy as np,csv,json,hashlib
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=[['split','model','stat','pct','lo','hi','positive_classes']]
for k in (0,1):
 def load(i):
  p=P(f'../P{i}');f=p/f'p{i}{k}.npz';assert sha(f)==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=load(978);b=load(977);y=a['y'];assert all(np.array_equal(a[x],b[x])for x in ('idx','y'));C=len(set(y));draw=np.random.default_rng(42).integers(C,size=(10000,C));B=lambda t:np.bincount(y,t,minlength=C)
 for j,name in enumerate(['DD','P376']):
  D=a['stats'][j,:,0]-a['stats'][j,:,1];L=b['loss'][:,:,j].sum(2).mean(0);sem,obs,top=D
  for key,x,v in [('semantic',sem,L),('top',top,L),('interaction',sem-top,L),('ratio',sem,obs)]:
   num=B(x)*100;den=B(v);q=den[draw].sum(1);h=num[draw].sum(1);assert np.all(q>0);row=[k+1,name,key,num.sum()/den.sum(),*np.percentile(h/q,[2.5,97.5]),int(sum(num>0))];print(*row[:3],np.round(row[3:],3));rows.append(row)
 np.savez_compressed(f'p979{k}.npz',idx=a['idx'],y=y,contrasts=a['stats'][:,:,0]-a['stats'][:,:,1],total=b['loss'].sum(3).mean(0))
with open('effects979.csv','w',newline='')as f:csv.writer(f).writerows(rows)
