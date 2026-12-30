from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 f=f'p1032{k}.npz';a=np.load(f);b=np.load(f'p1034{k}.npz');y=a['y'];assert str(b['code'])==sha('p1034.py') and str(b['ref'])==sha(f) and np.array_equal(y,b['y'])
 n,r,g,hit,w,success,_=b['rows'].T;keep=n>0;ap=a['ap'][:,0];u=b['ap'][:,0];I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'eligible',keep.sum(),'brackets',n.sum(),'AP0',sum((ap==0)&keep),'seconds',float(b['elapsed']))
 def ci(tag,v,m=n>=0):
  X=np.bincount(y[m],weights=v[m],minlength=C);Y=np.bincount(y[m],minlength=C);tot=Y[I].sum(1);sel=tot>0;lo,hi=np.percentile(100*X[I].sum(1)[sel]/tot[sel],[2.5,97.5]);z=[k+1,tag,m.sum(),100*v[m].mean(),lo,hi];rows.append(z);print(tag,m.sum(),np.round(z[-3:],3))
 for tag,v in [('repair',r),('harm',n-g),('net',r+g-n)]:ci(tag,v/np.maximum(n,1),keep)
 for tag,v in [('P376',ap),('cov',u),('delta',u-ap),('oracle',np.maximum(ap,u)),('first',success)]:ci(tag,v)
 ci('repair_first',(w+1)/2,hit==0);ci('harm_first',(1-w)/2,hit==1)
with open('effects1034.csv','w',newline='')as f:
 z=csv.writer(f);z.writerow('split measure n estimate lo hi'.split());z.writerows(rows)
