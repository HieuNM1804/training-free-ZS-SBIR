from pathlib import Path
import hashlib,json,csv,numpy as np
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
rows=[['ext','group','metric','n','mean','lo','hi','n_positive_classes']]
for k,n in enumerate((25,21)):
 a,b,c=[np.load(f'p{t}{k}.npz') for t in (902,903,904)]
 for u,t in zip([a,b,c],[902,903,904]):assert str(u['code'])==sha(f'p{t}.py')
 assert str(b['parent'])==sha(f'p902{k}.npz') and str(c['src'])==sha(f'p903{k}.npz') and str(b['ref'])==sha(f'../P896/p897{k}.npz')
 assert abs(a['drift']).max()<1e-5 and max(b['checks'])<2e-5 and max(c['err'])<2e-5 and max(b['drift'])==0
 v=b['v'].astype(float);ap=v[:,0]*100;r=b['rank'];z=c['z'];y=b['y'];assert np.array_equal(np.bincount(y),np.full(n,40));draw=np.random.default_rng(42).integers(n,size=(10000,n));allq=y>=0
 def report(metric,x,g='all',q=allq):
  sums=np.bincount(y[q],weights=x[q],minlength=n);w=np.bincount(y[q],minlength=n);tot=w[draw].sum(1);ok=tot>0;lo,hi=np.percentile(sums[draw].sum(1)[ok]/tot[ok],[2.5,97.5]);rows.append([k+1,g,metric,q.sum(),x[q].mean(),lo,hi,(sums>0).sum()]);print(k+1,g,metric,q.sum(),*np.round(rows[-1][4:7],4))
 for j,name in enumerate(['CLIP','DD','P376','P902','flip']):report(name,ap[:,j])
 for j,name in [(1,'DD'),(2,'P376'),(4,'flip')]:report('delta_'+name,ap[:,3]-ap[:,j])
 assert z.shape==(len(y),2,9) and abs(z[:,:,:4].sum(2)-z[:,:,4]).max()<1.e-8 and abs(z[:,:,5:7].sum(2)+z[:,:,3]-z[:,:,4]).max()<1.e-8
 assert abs(100*z[:,:,4]-(ap[:,3:5]-ap[:,2,None])).max()<.0001
 for j,g in enumerate(['shared','flip']):
  for h,metric in enumerate(['order','membership','denominator','tail','net','num_sym','den_sym','replacements','any_tie']):report(metric,z[:,j,h]*(100 if h<7 else 1),g)
  for h,metric in enumerate(['enter','exit','fix','break','pairs']):report(metric,r[:,5+5*j+h].astype(float),g)
  report('repair_net',r[:,7+5*j].astype(float)-r[:,8+5*j],g)
  for name,cond in [('hits_low',(r[:,2]<=200)&(ap[:,2]<50)),('first',r[:,2]==1),('late',(r[:,2]>1)&(r[:,2]<=200)),('empty',r[:,2]==201)]:
   if cond.any():report('delta_'+name,ap[:,3+j]-ap[:,2],g,cond)
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
