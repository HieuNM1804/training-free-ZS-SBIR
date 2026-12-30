from pathlib import Path as P
import csv,numpy as np,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','route','read','mode','n','mean','lo','hi','fixed','broken']]
for k in range(2):
 a=np.load(f'p967{k}.npz');m=np.load(f'p966{k}.npz');r=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t[i],a[i])for t in [m,r]for i in ['idx','y']);assert a['code']==sha('p967.py') and m['code']==sha('p966.py') and a['ref']==sha(f'p966{k}.npz') and a['b']==sha(f'../P930/p931b{k}.npz');print('cost',k,m['elapsed'],a['elapsed'],a['peak'],'err',max(m['err']),max(a['err']),abs(a['checks'][:,:,:4]).max((0,1)),'cos',a['delta'].mean(0))
 for h,title in enumerate(['P376','DD']):
  ok=r['R'][:,h,0]>=0;s=a['scores'][ok,h].astype(float);n=np.bincount(y[ok],minlength=C);assert np.isfinite(s).all();print(k,title,'baseline flips',np.sum((s[:,0,0,0]<=s[:,2,0,0])|(s[:,0,0,0]>=s[:,1,0,0])))
  for u,v,side in [(1,0,'sketch'),(0,1,'photo'),(1,1,'both')]:
   def vote(i):
    x,b,d=s[:,:,u*i,v*i].T;return 50+25*(np.sign(x-b)+np.sign(x-d)),(x>b).sum(),(x<d).sum()
   for j,key in enumerate(['base','patch','reverse','both_pos','both_neg','gain_pos','gain_reverse']):
    x,fix,hurt=vote(j)if j<5 else(vote(1)[0]-vote(8-j)[0],None,None);num=np.bincount(y[ok],weights=x,minlength=C);row=[k+1,title,side,key,len(x),x.mean(),*np.percentile(num[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),fix,hurt];rows.append(row)
    if title=='P376' and (side=='sketch' or j==1):print(side,key,np.round(row[5:8],3),fix,hurt)
with open('effects967.csv','w',newline='')as f:csv.writer(f).writerows(rows)
