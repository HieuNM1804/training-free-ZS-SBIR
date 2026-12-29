from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','sample','metric','method','n','mean','lo','hi']]
for k in [0,1]:
 z=np.load(f'p782{k}.npz');assert z['code']==hashlib.sha256(Path('p782.py').read_bytes()).hexdigest();ids=z['ids'];assert np.all(np.diff(ids)>0)
 for tag,h in [('paired',767),('floor',780)]:
  w=np.load(f'p{h}{k}.npz');j=np.searchsorted(ids,w['ids'].ravel());assert np.array_equal(ids[j],w['ids'].ravel());y=z['checks'][j,0];assert np.array_equal(y,w['y'].repeat(2) if h==767 else w['checks'][:,0]);e=abs(z['ap'][j,0]-w['ap'][:,1]);print(k+1,tag,len(y),'err',e.max());assert e.max()<1e-5
  n=np.bincount(y);b=np.random.default_rng(42).integers(len(n),size=(10000,len(n)));den=n[b].sum(1);mask=z['p'][j]==0;assert np.array_equal(mask,z['detail'][j,2,:]==0)
  for metric,X in [('AP',z['ap'][j]*100.),('zero',mask*100.),('tie',(z['detail'][j,0,:]>1)*100.),('new',100.*(mask&~mask[:,1:2])),('rescue',100.*(~mask&mask[:,1:2]))]:
   nn,cos,ll,nl,ln=X.astype(float).T;S=(nl-ll+nn-ln)*.5;P=(ln-ll+nn-nl)*.5;assert abs(S+P+ll-nn).max()<1e-9
   for label,v in zip(['NN','cos','LL','NL','LN','S','P','frame'],[nn,cos,ll,nl,ln,S,P,ll-cos]):
    B=np.bincount(y,weights=v)[b].sum(1);row=[k+1,tag,metric,label,len(j),v.mean(),*np.quantile(B[den>0]/den[den>0],[.025,.975])];rows.append(row)
    if metric in ('AP','zero') and (tag=='paired' or label in ('NN','cos','NL','LN')): print(metric,label,np.round(row[5:],3))
with open('results782.csv','w',newline='')as f:csv.writer(f).writerows(rows)
