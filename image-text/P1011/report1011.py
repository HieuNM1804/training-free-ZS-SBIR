from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 a=np.load(f'p1011{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);assert len(n)==C and (n==40).all() and sha('p1011.py')==str(a['code']) and sha(f)==str(a['ref']) and all(np.array_equal(a[i],b[i])for i in ('y','idx'));sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,'cost',float(a['elapsed']),int(a['peak']),max(a['err']))
 for h,method in enumerate(['P376','DD']):
  X=a['O'][:,h];ap=X[:,0];num=X[:,1];assert abs(ap-b['ap'][:,3+2*h]).max()<1e-5;print(method,'base',round(ap.mean()*100,5),'zeros',int((num==0).sum()))
  for i,ep in enumerate(a['eps']):
   upper,no_loss,promo,least,most,opt=X[:,2+i*6:8+i*6].T
   assert (least<=num).all()and(most>=num).all()and (upper>=no_loss-1e-8).all()and(no_loss>=ap-1e-8).all()
   for key,v in [('base',ap),('best',upper),('gain',upper-ap),('no_loss',no_loss),('all_up',promo),('zero_to_hit',(num==0)&(most>0)),('over1',upper-ap>.01),('over5',upper-ap>.05),('lost',opt<num)]:
    z=np.bincount(y,100*v);lo,hi=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,method,ep,key,v.mean()*100,lo,hi])
   print('ratio %.4f'%np.exp(ep), 'bound,delta,lo,hi,preserve,promote',np.round([upper.mean()*100,*rows[-7][4:],no_loss.mean()*100,promo.mean()*100],4))
with P('effects1011.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','route','epsilon','metric','mean','lower','upper']);w.writerows(rows)
