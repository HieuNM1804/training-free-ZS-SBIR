from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 z=np.load(f'p1050{k}.npz');assert str(z['code'])==sha('p1050.py');i,y,f,w,a,r,g,control,h,e,geom=z['out'].T;y=y.astype(int);t=np.load(f'p1049{k}.npz')['out'];assert np.array_equal(y,t[:,1]) and np.array_equal(f,t[:,8]) and np.max(abs(a-t[:,2]))<1e-5
 assert np.array_equal(i,np.arange(len(y))) and max(e.max(),geom.max())<1e-5
 I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'timing',z['elapsed'],'n',len(y),'errors',e.max(),geom.max())
 for scope,m in [('all',i>=0),('mapped',w>=0),('big',t[:,5]-a>.1)]:
  D=np.bincount(y[m],minlength=C)[I].sum(1);sel=D>0
  for name,x in [('P376',a),('demote_class',t[:,5]),('drop',r),('projection',g),('random',control),('project_minus_random',g-control),('drop_delta',r-a),('projection_delta',g-a),('oracle',np.maximum.reduce((a,r,g))),('miss',w<0)]:
   v=np.bincount(y[m],100*x[m],minlength=C);ci=np.percentile(v[I].sum(1)[sel]/D[sel],[2.5,97.5]);rows.append([k+1,scope,name,m.sum(),100*x[m].mean(),*ci]);
   if scope=='all' or name in ['oracle','P376','projection','demote_class']:print(scope,name,m.sum(),np.round(rows[-1][-3:],5))
with open('effects1050.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split scope name nq estimate lo hi'.split());w.writerows(rows)
