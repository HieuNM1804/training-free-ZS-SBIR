from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 z=np.load(f'p1051{k}.npz');assert str(z['code'])==sha('p1051.py');i,y,f,w,a,b,g,h,d,r,x,v,e=z['out'].T;y=y.astype(int);t=np.load(f'p1050{k}.npz')['out'];u=np.load(f'p1049{k}.npz')['out'];assert np.array_equal(z['out'][:,:4],t[:,:4]);err=np.max(abs(np.stack([a-t[:,4],b-u[:,5],g-t[:,6]])),1);print(k+1,'sec',float(z['elapsed']),'maxerr',err,'word change rerun',max(abs(d-t[:,5])),np.mean(abs(d-t[:,5])));assert err.max()<1e-5
 I=np.random.default_rng(42).integers(C,size=(10000,C));
 for scope,m in [('all',i>=0),('mapped',w>=0),('big_mapped',(w>=0)&(b-a>.1))]:
  D=np.bincount(y[m],minlength=C)[I].sum(1);sel=D>0
  for name,val in [('reference',a),('demotion',b),('project',g),('residual',h-g),('collateral',b-h),('contrast',2*h-g-b),('drop',d),('drop_residual',r-d),('drop_collateral',b-r),('first_false_share',x),('first_true_share',v),('proj_drop',g-a<-.01)]:
   q=np.bincount(y[m],100*val[m],minlength=C);ci=np.percentile(q[I].sum(1)[sel]/D[sel],[2.5,97.5]);rows.append([k+1,scope,name,m.sum(),100*val[m].mean(),*ci]);
   if scope=='all' or name in ['residual','collateral','contrast','first_false_share','first_true_share']:print(scope,name,m.sum(),np.round(rows[-1][-3:],5))
with open('effects1051.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split scope name nq estimate lo hi'.split());w.writerows(rows)
