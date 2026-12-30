from pathlib import Path
import numpy as np, csv, hashlib, itertools
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 b=np.load(f'p1047{k}.npz');assert str(b['code'])==sha('p1047.py') and str(b['ref'])==sha(f'p1045{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print(k+1,'seconds',float(b['elapsed']),'err',b['err']);n=b['n'];u=b['out']/np.maximum(n[:,:,None,None],1);v=u[:,:,:,0]-u[:,:,:,2:].mean(-1);a=np.zeros((*n.shape,3))
 for order in itertools.permutations(range(3)):
  z=0
  for j in order:
   w=z|(1<<j);a[:,:,j]+=(v[:,:,w]-v[:,:,z])/6;z=w
 assert np.max(abs(a.sum(-1)-v[:,:,7]))<1e-10
 for i,tag in enumerate(['all','wrong','right']):
  m=n[:,i]>0;t=y[m];d=np.bincount(t,minlength=C)[I].sum(1);sel=d>0
  for name,x in zip(('parallel','mixed','norm','total','initial','removed','null'),[*a[m,i].T,v[m,i,7],u[m,i,0,0],u[m,i,7,0],u[m,i,7,2:].mean(-1)]):
   r=np.bincount(t,100*x,minlength=C)[I].sum(1);lo,hi=np.percentile(r[sel]/d[sel],[2.5,97.5]);loo=[100*x[t!=c].mean()for c in range(C)];z=[k+1,tag,name,len(t),x.mean()*100,lo,hi,min(loo),max(loo)];rows.append(z)
   if tag=='wrong':print(name,len(t),np.round(z[4:],4))
with open('effects1047.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag measure nq estimate lo hi loo_min loo_max'.split());w.writerows(rows)
