import json,csv,hashlib,numpy as np
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];groups=[]
for k,C in enumerate([25,21]):
 a=np.load(f'p1014{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);X=a['O'];ap=X[:,0];num=X[:,1];archives=np.load(f'../P376/{k}.npz');old=archives['scores'][:,k,2].astype(float)
 assert len(n)==C and len(y)==[14179,12694][k] and np.array_equal(a['idx'],np.arange(len(y))) and sha('p1014.py')==str(a['code']) and sha(f)==str(a['ref']) and np.array_equal(y,archives['y']) and np.array_equal(y[b['idx']],b['y'])
 assert np.max(a['checks'])<1e-5 and np.isfinite(X).all() and abs(ap.mean()-old.mean())<1e-4
 prev=np.load(f'../P1012/p1012{k}.npz');enc=json.loads(P(f'../P376/encoded{k}.json').read_text())
 assert str(a['photo_sha'])==str(archives['gallery']) and str(a['qsha'])==enc['qsha'] and str(a['psha'])==str(archives['psha'])
 assert a['checks'].shape==ap.shape and all(np.array_equal(a[v],prev[v])for v in ['O','idx','eps','y'])
 print('RGB replay identical',len(ap),'all KD checks',len(a['checks']),'zero recovered',((num==0)&(X[:,6]>0)).sum())
 sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k+1,'time',float(a['elapsed']),'error vs KD, sample, full mean abs/max/avg',max(a['checks']),max(a['err']),abs(ap-old).mean(),abs(ap-old).max(),(ap-old).mean());print('n',len(y),'base',ap.mean()*100,'zeros',int((num==0).sum()))
 for i,ep in enumerate(a['eps']):
  upper,no_loss,promo,least,most,opt=X[:,2+i*6:8+i*6].T
  assert (least<=num).all()and(most>=num).all()and(upper>=no_loss-1e-8).all()and(no_loss>=ap-1e-8).all()
  for key,v in [('base',ap),('best',upper),('gain',upper-ap),('no_loss',no_loss),('all_up',promo),('zero_to_hit',(num==0)&(most>0)),('lost',opt<num)]:
   z=np.bincount(y,100*v);lo,hi=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,ep,key,v.mean()*100,lo,hi]);groups.extend([[k+1,ep,key,j,n[j],z[j]/n[j]]for j in range(C)])
   print('%g'%ep,key,*np.round(rows[-1][3:],5))
for file,header,values in [('effects1014.csv','mean lower upper',rows),('classes1014.csv','class n mean',groups)]:
 with P(file).open('w',newline='')as f:
  w=csv.writer(f);w.writerow(['split','epsilon','metric',*header.split()]);w.writerows(values)
