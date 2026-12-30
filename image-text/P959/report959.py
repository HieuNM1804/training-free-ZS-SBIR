from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','test','metric','count','mean','lo','hi']]
for k in range(2):
 a=np.load(f'p959{k}.npz');z=np.load(f'../P956/p957{k}.npz');assert str(a['code'])==sha('p959.py') and str(a['ref'])==sha(f'../P956/p957{k}.npz') and all(np.array_equal(z[i],a[i])for i in ('idx','y')) and max(a['err'])<1e-5
 y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));ap,same,empty,hits=a['mass'].T;loss=1-ap;assert np.all(same>=0) and np.all(loss-same>=-1.e-7);print('errs/cost',k,max(a['err']),a['build'],a['analysis'],a['peak'])
 def emit(test,key,u,v=np.ones(len(y))):
  if not np.any(v):return
  f=lambda w:np.bincount(y,weights=w,minlength=C);h=100*f(u);b=f(v);i=h[sel].sum(1);j=b[sel].sum(1);r=[k+1,test,key,int(sum(v>0)),h.sum()/b.sum(),*np.percentile(i[j>0]/j[j>0],[2.5,97.5])];rows.append(r)
  if test in ['AP','200_same','all_same','200_diff','all_diff']:print(test,key,r[3],np.round(r[4:],3))
 for name,v in [('lost',loss),('same',same),('diff',loss-same-empty),('empty',empty)]:emit('AP',name,v)
 emit('AP','fraction',same,loss);emit('AP','fraction_hits',same,loss-empty)
 for h,title in enumerate(['200','all']):
  for j,typ in enumerate(['same','diff','both']):
   label=title+'_'+typ;n,x,g=a['res'][:,h,j,0,:].T;ok=n>0;f=np.maximum(n,1);emit(label,'coverage',ok);emit(label,'win',(ok+x/f)*.5,ok);emit(label,'shuffled',(ok+g/f)*.5,ok);emit(label,'gain',(x-g)*.5/f,ok);m,u,v=a['res'][:,h,j,1,:].T;emit(label,'exact',.5*(m+u),m)
with open('effects959.csv','w',newline='')as f:csv.writer(f).writerows(rows)
