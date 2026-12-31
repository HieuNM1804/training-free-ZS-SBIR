from pathlib import Path as P
import numpy as np,csv
D=P(__file__).resolve().parent;rows=[]
for i in [1,2]:
 b=np.load(D.parent/f'P1095/words{i}.npz');c=np.load(D.parent/f'P1111/words{i}.npz');assert b['err'].max()<2e-6
 for k in ['idx','src']:np.testing.assert_array_equal(b[k],c[k])
 w=c['w'];Y=c['y'];v=np.where(w[None,None,:]>=0,c['sketch'],-np.inf);assert ((v==v.max(-1,keepdims=True)).sum(-1)==1).all()
 pred=v.argmax(-1);R=pred[:,2];C=len(w);W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
 X=100-b['auc'].mean(0,dtype=float)[:,:,:2];assert X.shape==(len(Y),C,2)
 H=X[np.arange(len(Y)),R];A=(X.sum(1)-H-X[np.arange(len(Y)),Y])/(C-2)
 wrong=(w[Y]>=0)&(R!=Y)
 for name,m in [('all',wrong),('FP_right',wrong&(pred[:,1]==Y)),('source_right',wrong&(np.where(w[None,:]>=0,c['photo'][c['src']],-np.inf).argmax(1)==Y))]:
  y=Y[m];count=np.bincount(y,minlength=C);den=W@count
  for label,V in [('rival',H),('other',A),('contrast',H-A)]:
   T=V[m];delta=T[:,1]-T[:,0];u=W@np.bincount(y,weights=delta,minlength=C);ci=np.percentile(u[den>0]/den[den>0],[2.5,97.5]);row=[i,name,label,len(y),sum(count>0),*T.mean(0),delta.mean(),*ci];rows.append(row);print(*row[:5],np.round(row[5:],3))
 np.savez_compressed(D/f'pair{i}.npz',idx=c['idx'][wrong],truth=Y[wrong],rival=R[wrong],pred=pred[wrong],H=H[wrong],A=A[wrong])
with (D/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split cohort target n classes CLIP FP delta lo hi'.split());w.writerows(rows)
