from pathlib import Path as P
import hashlib,numpy as np,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','route','test','count','mean','lo','hi']]
for k in (0,1):
 a=np.load(f'p963{k}.npz');z=np.load(f'p961{k}.npz');r=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t[i],a[i]) for t in (r,z) for i in ('idx','y'));assert sha('p963.py')==str(a['code']) and sha(f'p961{k}.npz')==str(a['ref']) and max(a['err'])<1e-10;print('cost',k,a['elapsed'],a['peak'],max(a['err']))
 for j,name in enumerate(['P376','DD']):
  b=r['R'][:,j];q=b[:,0]>=0;v=a['vals'][q,j];x,l,h=v.transpose(1,0,2);A=50+25*(np.sign(x-l)+np.sign(x-h));print('control',name,np.sum(A[:,-1]!=50));assert (A[:,-1]==50).all();n=np.bincount(y[q],minlength=C)
  def emit(test,d):
   u=np.bincount(y[q],weights=d,minlength=C);row=[k+1,name,test,len(d),d.mean(),*np.percentile(u[sel].sum(1)/n[sel].sum(1),[2.5,97.5])];rows.append(row)
   if test in ['family','single','rand','vs_single','vs_rand','family_num']: print(k+1,name,test,len(d),np.round(row[-3:],3))
  for test,d in zip([s+c for s in ['family','single','rand']for c in ['','_num','_q','_p','_ratio']]+['baseline'],A.T):emit(test,d)
  emit('vs_single',A[:,0]-A[:,5]);emit('vs_rand',A[:,0]-A[:,10])
with open('effects963.csv','w',newline='')as f:csv.writer(f).writerows(rows)
