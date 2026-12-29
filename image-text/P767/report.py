from pathlib import Path
import numpy as np,csv,hashlib,json,sys
name=sys.argv[1] if len(sys.argv)>1 else 'p767';rows=[['split','depth','contrast','stat','mean','lo','hi']]
for k in range(2):
 f=np.load(f'{name}{k}.npz');assert f['code']==hashlib.sha256(Path(name+'.py').read_bytes()).hexdigest();d=f['detail'];y=f['y'];C=25 if k==0 else 21;assert d.shape==(C*20,2,4,2,5);assert np.all(np.bincount(y)==20);assert np.unique(f['src']).size==C*20 and np.unique(f['ids']).size==40*C;assert f['checks'].max()<1e-8
 t=np.random.default_rng(42).integers(0,C,(10000,C));dc=d.reshape(C,40,4,2,5).mean(1)*100;assert abs(dc[:,:,:,1]-dc[:,:,:,2]-dc[:,:,:,3]).max()<1e-8
 def add(depth,j,what,x):
  row=[k+1,depth,j,what,x.mean(),*np.quantile(x[t].mean(1),[.025,.975])];rows.append(row)
  if what in ['AP','mass','D-PN'] and (j=='DD' or what!='mass'):print(k+1,depth,j,what,np.round(row[4:],4))
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS']):
  add('KD',m,'AP',f['ap'][:,j].reshape(C,40).mean(1)*100);add('KD',m,'P200',f['p'][:,j].reshape(C,40).mean(1)*100)
 for h,cut in enumerate(['all','200']):
  for j,m in enumerate(['DD','P376','cos_DD','cos_natural','diff_DD','diff_P376']):
   X=dc[:,j,h] if j<4 else dc[:,j-4,h]-dc[:,j-2,h]
   for w,x in zip(['mass','D','PN','D-PN','ties'],X.T):add(cut,m,w,x)
with open('results.csv','w',newline='')as file:csv.writer(file).writerows(rows)
