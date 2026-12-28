from audit import *
rows=[['ext','factor','measure','targets','matched','classes','own','other','advantage','lo','hi']]
for k in range(2):
 p=np.load(A.parent/f'P472/{k}.npz');a=np.load(A.parent/f'P474/{k}.npz');assert all(np.array_equal(p[f],a[f]) for f in ['idx','w','y']);r=p['r'].astype(int);y=p['y'];idx=np.arange(len(y));ok=(p['w'][y]>=0)&(r[idx,y,0]>512)&(r[idx,y,1]>32);hits=100.*(a['count']>0)
 for mul in (1.05,2):
  own=[];other=[];lab=[]
  for j in idx[ok]:
   c=y[j];u=r[:,c,0];v=u[j];w=idx[(y!=c)&(r[:,c,1]>32)&(u>512)&(np.maximum(v,u)<=mul*np.minimum(v,u))];w=w[np.argsort(abs(np.log(u[w]/v)),kind='stable')[:10]]
   if len(w):own.append(hits[j,:,c]);other.append(hits[w,:,c].mean(0));lab.append(c)
  def measures(v):
   m=np.array(v);return np.column_stack([m,m[:,1]-m[:,0],m[:,1]-m[:,2]])
  x=measures(own);z=measures(other)
  for j,tag in enumerate(['real','reflect','rotate','rotate32','reflect-real','reflect-rotate']):
   row=[k+1,mul,tag,int(ok.sum()),len(lab),len(set(lab)),x[:,j].mean(),z[:,j].mean(),*ci(x[:,j]-z[:,j],np.array(lab))[:3]];rows.append(row);print(*row[:6],np.round(row[6:],3))
table(A/'matched.csv',rows)
