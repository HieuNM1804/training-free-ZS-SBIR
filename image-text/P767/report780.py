from pathlib import Path
import numpy as np,csv,json,hashlib
D=Path('../P376');rows=[['split','group','stat','n','mean','lo','hi']]
for k,N in enumerate([17100,12552]):
 z=np.load(f'p780{k}.npz');f=np.load(D/f'{k}.npz');idx=z['ids'];v=f['scores'][idx];y=f['y'][idx];g=z['checks'][:,1];r=z['detail'];assert np.array_equal(idx,np.flatnonzero(f['scores'][:,1,2]==0)) and np.array_equal(y,z['checks'][:,0]);assert z['code']==hashlib.sha256(Path('p780.py').read_bytes()).hexdigest() and z['proof'][1]==f['psha']
 a=np.abs(z['ap'][:,1]-v[:,k,2])*100;print('replay',k,len(y),a.mean(),a.max(),sum(r[:,1,1]>0));t=np.arange(1,N-199);L=N-200;null=(np.mean(1/(200+t))+((g-1)/(L-1))*np.mean((t-1)/(200+t)));ap=v[:,0,2];rank=r[:,0,1];print('rank 10/50/90',np.quantile(rank,[.1,.5,.9]))
 def add(tag,x,m=None):
  if m is None:m=np.ones(len(y),bool)
  u=np.bincount(y,weights=m);s=np.bincount(y,weights=m*x);ix=np.random.default_rng(42).integers(len(u),size=(10000,len(u)));d=u[ix].sum(1);b=s[ix].sum(1);row=[k+1,group,tag,m.sum(),x[m].mean(),*np.percentile(b[d>0]/d[d>0],[2.5,97.5])];rows.append(row)
  if group=='all' or tag=='hit400':print(group,tag,m.sum(),np.round(row[4:],3))
 group='all'; add('mode_pct',r[:,5,1]*.5);add('first',rank);add('apall',100*ap);add('null',100*null)
 for i in (200,400,1000,2000):
  add('hit'+str(i),100.*(rank<=i));add('nullhit'+str(i),100*(1-np.prod(1-g[:,None]/(L-np.arange(i-200)),axis=1)))
 for j in (0,2,3,4):add('hit200_arm'+str(j),100.*(r[:,0,j]<=200))
 for group,m in [('under',ap<=null),('middle',(ap>null)&(ap<2*null)),('double',ap>=2*null)]:
  add('hit400',100.*(rank<=400),m);add('first',rank,m)
with open('results780.csv','w',newline='')as o:csv.writer(o).writerows(rows)
