from pathlib import Path as P
import csv,numpy as np,json,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','weight','test','pct','lo','hi']]
for k in range(2):
 a=np.load(f'p1002{k}.npz');b=np.load(f'../P1001/p1001{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(a[i],b[i])for i in ('idx','y'));assert a['code']==sha('p1002.py')and a['ref']==sha(f'../P1001/p1001{k}.npz')and max(a['err'])<1e-8
 X=a['stats'];e=X[:,:,0]==0;assert X.shape==(len(y),2,19) and np.allclose(e+X[:,:,1]+X[:,:,2]+b['rows'][:,:2],1,atol=1e-8,rtol=0);print(k,'cost',a['elapsed'],a['peak'],'err',max(a['err']),'zero',e.sum(0),'brute',a['checks'])
 def rate(v,d):
  B=lambda u:np.bincount(y,u,minlength=C);m=B(v)*100;n=B(d);assert (n[sel].sum(1)>0).all();return np.r_[m.sum()/n.sum(),m[sel].sum(1)/n[sel].sum(1)]
 def emit(key,r):
  row=[k+1,group,key,r[0],*np.percentile(r[1:],[2.5,97.5])];rows.append(row);print(*row[:3],np.round(row[3:],3))
 for group,offset in [('AP',1),('pairs',10)]:
  z=X[:,:,offset:offset+9];assert np.allclose(z[:,:,0],z[:,:,2:5].sum(2));n=z[:,:,2];print(group,'discordant',n.sum(0));bal=[]
  for j,key in enumerate(['native','both','sketch','photo']):
   v=z[:,:,5+j];keep=rate(v[:,0],n[:,0]);fix=rate(v[:,1],n[:,1]);bal.append((keep+fix)/2);emit(key+'_retain',keep);emit(key+'_fix',fix);emit(key+'_balanced',bal[-1])
  for j,key in [(1,'both'),(2,'sketch')]:emit('photo_vs_'+key,bal[3]-bal[j])
with open('effects1002.csv','w',newline='')as f:csv.writer(f).writerows(rows)
