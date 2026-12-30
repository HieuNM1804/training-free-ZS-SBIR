from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','baseline','metric','n','mean','lo','hi']]
for k in range(2):
 z=np.load(f'p956b{k}.npz');a=np.load(f'../P930/p931b{k}.npz');m=np.load(f'../P945/p946{k}.npz');print('elapsed',z['elapsed'],'AP',a['ap'].shape)
 assert all(str(z[q])==sha(p)for q,p in [('ref',f'../P930/p931b{k}.npz'),('code','p956b.py'),('src',f'../P945/p946{k}.npz')]);assert all(np.array_equal(z[i],v[i])for i in ['idx','y']for v in [a,m]);y=z['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,name in enumerate(['P376','DD']):
  b,f,h,t,r,last=z['out'][:,j].astype(float).T;best=f;print('exact check',name,max(abs(b-t)),sum(b!=t),max(abs(b-a['ap'][:,[3,5][j]])),min(best-t),sum(r==1));assert np.all(best>=t-2e-6) and np.array_equal(b,t) and np.array_equal(b,a['ap'][:,[3,5][j]])
  for key,x in [('baseline',b),('fixed',t),('source_first',f),('best',best),('gain',best-t),('n_out',r>200),('no_hit_to_one',(b==0)&(f==1)),('gain_no_hit',(best-t)*(b==0)),('gain_hit',(best-t)*(b>0)),('gain_ge10',(best-t)*(h>=10)),('gain_1_9',(best-t)*((h>0)&(h<10))),('first_loss',f<t)]:
   n=np.bincount(y,minlength=C);v=np.bincount(y,x.astype(float)*100,minlength=C);row=[k+1,name,key,len(x),x.mean()*100,*np.percentile(v[sel].sum(1)/n[sel].sum(1),[2.5,97.5])];rows.append(row);print(key,np.round(row[-3:],4))
with open('effects956b.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)
