from pathlib import Path as P
import numpy as np,hashlib,csv,json,math
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','metric','n','count','mean','low','high']]
for k in range(2):
 a=np.load(f'p1004{k}.npz');b=np.load(f'../P1003/p1003{k}.npz');d=np.load(f'../P974/p974c{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(a[i],t[i])for t in (b,d)for i in ('idx','y'));assert a['code']==sha('p1004.py')and a['ref']==sha(f'../P1003/p1003{k}.npz')and max(a['err'])<1e-8
 F,Pn,H,J,A,B=a['stats'].transpose(2,0,1);assert np.allclose((B if k else A),b['stats'][:,:7],rtol=0,atol=1.e-8);r=F[:,1];q=H[:,1]==0;N=int(a['size']);print(k+1,'time',a['elapsed'],'peak',a['peak'],'maxerr',max(a['err']),'ties',sum(q!=(r>200)),(H!=J).sum(),'zero',q.sum(),'rank pct',np.percentile(r[q],[0,25,50,75,100]))
 def emit(key,t,m=q):
  x=np.bincount(y[m],t[m],minlength=C)*100;n=np.bincount(y[m],minlength=C);u=x[sel].sum(1);v=n[sel].sum(1);row=[k+1,key,m.sum(),t[m].sum(),x.sum()/n.sum(),*np.percentile(u[v>0]/v[v>0],[2.5,97.5])];rows.append(row);print(key,np.round(row[2:],4))
 prob=np.array([math.exp(sum(math.log1p(-int(c)/(N-200-i))for i in range(max(0,int(t)-201))))for t,c in zip(r,Pn[:,1])]);emit('rank201_400',(r>200)&(r<=400));emit('rank401_plus',r>400);emit('null_survival',prob,q&(r>200));emit('allmiss',(H==0).all(1));emit('ap_all',A[:,1]);emit('best_AP200',B.max(1));emit('P376_good32',d['rank'][:,1]<=32);emit('P376_good512',d['rank'][:,1]<=512);emit('Vhit',H[:,0]>0);emit('DDhit',H[:,6]>0);emit('zero',q,np.ones(len(y),bool));emit('P376_AP',B[:,1] if k else A[:,1],np.ones(len(y),bool))
with open('effects1004.csv','w',newline='')as f:csv.writer(f).writerows(rows)
