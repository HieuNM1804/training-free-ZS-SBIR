from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','metric','mean','lo','hi','classes_positive']]
for k in range(2):
 a=np.load(f'p1003{k}.npz');b=np.load(f'../P1001/p1001{k}.npz');d=np.load(f'../P964/p968{k}.npz');e=np.load(f'../P1002/p1002{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(a[i],t[i])for t in (b,d,e)for i in ('idx','y'))
 assert a['code']==sha('p1003.py')and a['ref']==sha(f'../P1001/p1001{k}.npz') and a['dd']==sha(f'../P964/p968{k}.npz') and max(a['err'])<1e-5
 x=a['stats'];q=x[:,7]==0;L=1-x[:,1];assert x.shape==(len(y),17) and np.allclose(L,x[:,8]+x[:,12]+q,atol=1e-10,rtol=0);assert np.allclose(x[:,[8,9]],e['stats'][:,1,[1,4]],atol=1e-10,rtol=0);assert np.array_equal(x[:,[13,14]],e['stats'][:,1,[10,13]])
 print(k+1,'time',a['elapsed'],'peak',a['peak'],'replay',max(a['err']),'n',len(y),'counts',x[:,13:].sum(0),'zero',sum(q));
 def emit(key,v,w=np.ones(len(y))):
  B=lambda x:np.bincount(y,x,minlength=C);g=B(v)*100;n=B(w);out=[k+1,key,g.sum()/n.sum(),*np.percentile(g[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),sum(g>0)];print(key,np.round(out[2:],5));rows.append(out)
 for key,v in [('p376',x[:,1]),('loss',L),('strict',x[:,8]),('shared2',x[:,9]),('shared3',x[:,10]),('shared7',x[:,11]),('ties',x[:,12]),('empty',q)]:emit(key,v)
 emit('fraction_all_loss',x[:,11],L);emit('fraction_pairs',x[:,16],x[:,13]);emit('excess4',x[:,11]-.04)
with open('effects1003.csv','w',newline='')as f:csv.writer(f).writerows(rows)
