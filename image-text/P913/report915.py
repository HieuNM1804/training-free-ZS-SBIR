import csv,hashlib,numpy as np
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','group','metric','contrast','n','classes','mean','lo','hi','positive']]
for k,n in enumerate((25,21)):
 a=np.load(f'p914{k}.npz');b=np.load(f'p915{k}.npz');r=np.load(f'../P902/p903{k}.npz');v=np.load(f'../P865/p865b{k}.npz');q=np.load(f'../P376/{k}.npz')
 assert str(a['code'])==sha('p914.py') and str(b['code'])==sha('p915.py') and str(b['src'])==sha(f'p914{k}.npz') and str(a['src'])==sha(f'../P902/p903{k}.npz')
 y=b['y'];i=b['idx'];X=b['D']*100;assert np.array_equal(y,v['y'][i]) and np.array_equal(i,r['idx']) and np.array_equal(y,q['y'][i]) and (np.bincount(y)==40).all();print('checks',k,a['drift'],b['drift'],max(b['err']),max(b['auc_check']))
 assert a['drift']==0 and max(b['err'])<2e-5 and b['drift']<2e-5 and max(b['auc_check'])<1e-12 and np.isfinite(X).all()
 h=v['ap'][i].max(1)<.5;rank=q['ranks'][i].min(1);idx=np.random.default_rng(42).integers(n,size=(10000,n));assert np.array_equal(rank==0,q['w'][i]==-1)
 for group,ok in [('all',y>=0),('below32',rank>32),('in32',(rank>0)&(rank<=32)),('missing',rank==0),('hard',h),('other',~h),('below512',rank>512)]:
  w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);good=den>0
  for j,name in enumerate(['AP','P200','top1','AUC']):
   D=X[ok,j];V,L,C,B,S,F,A=D.T
   for label,x in zip('visual logits postCos P376 softPhoto softSketch DD logits-postCos visual-P376 softPhoto-P376 softSketch-P376 sketchEffect photoEffect'.split(),[*D.T,L-C,V-B,S-B,F-B,(F-L+C-S)/2,(S-L+C-F)/2]):
    u=np.bincount(y[ok],weights=x,minlength=n);rows.append([k+1,group,name,label,len(x),sum(w>0),x.mean(),*np.percentile(u[idx].sum(1)[good]/den[good],[2.5,97.5]),sum(u>0)])
   if j in (0,3):print(k+1,group,name,len(D),sum(w>0),np.round(D.mean(0),2),np.round(rows[-6][6:9],2))
with open('effects915.csv','w',newline='')as f:csv.writer(f).writerows(rows)
