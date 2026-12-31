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
 ix=np.where(wrong)[0];assert len(ix)==[150,143][i-1]
 np.testing.assert_array_equal(c['idx'][ix],np.load(D.parent/f'P1119/pair{i}.npz')['idx'])
 halves=100-b['auc'][:,:,:,:2].astype(float)
 for name,pairs in [('mean',[(X,X)]),('cross',[(halves[j],halves[1-j]) for j in range(2)])]:
  kept=[];data=[];links=[]
  for n in ix:
   obs=[];k=R[n];u=Y[n];alt=np.flatnonzero((w>=0)&(np.arange(C)!=k)&(np.arange(C)!=u))
   for j,(M,T) in enumerate(pairs):
    dist=np.abs(M[n,k,0]-M[n,alt,0]);v=dist.min()
    if v>5:continue
    match=alt[dist==v];obs.append(np.r_[T[n,k],T[n,match].mean(0),v]);links.extend((n,j,k,z) for z in match)
   if obs:kept.append(n);data.append(np.mean(obs,axis=0))
  dt=np.array(data);y=Y[kept];count=np.bincount(y,minlength=C);den=W@count;h,f,a,g,t=dt.T
  assert np.isfinite(dt).all() and max(t)<=5
  np.savez_compressed(D/f'{name}{i}.npz',idx=c['idx'][kept],values=dt,links=links,y=y)
  for label,vals in [('rival',f-h),('matched',g-a),('contrast',f-h-g+a),('balance',h-a)]:
   u=W@np.bincount(y,weights=vals,minlength=C);ci=np.percentile(u[den>0]/den[den>0],[2.5,97.5]);row=[i,name,label,len(y),sum(count>0),*dt.mean(0),vals.mean(),*ci];rows.append(row);print(*row[:5],np.round(row[5:],3))
with (D/'summary.csv').open('w',newline='') as out:
 z=csv.writer(out);z.writerow('split match comparison n classes native_rival fp_rival native_control fp_control distance effect lo hi'.split());z.writerows(rows)
