from audit import *
rows=[['ext','arm','n','matched','classes','hits','own','other','gap','lo','hi','coverage']]
for k in [0,1]:
 a=np.load(A/f'{k}.npz');p=np.load(A.parent/f'P472/{k}.npz');r=p['r'].astype(int);assert all(np.array_equal(a[f],p[f])for f in ['idx','y','w']);assert np.array_equal(a['count'][:,0],r[:,:,5]) and np.array_equal(a['count'][:,5],r[:,:,6]);print('err',a['err']);y=p['y'];i=np.arange(len(y));sel=(p['w'][y]>=0)&(r[i,y,0]>512)&(r[i,y,1]>32);h=100.*(a['count']>0);targets=i[sel];own=[];other=[];lab=[]
 for j in targets:
  c=y[j];u=r[:,c,0];v=u[j];q=i[(y!=c)&(r[:,c,1]>32)&(u>512)&(np.maximum(v,u)<=1.05*np.minimum(v,u))];q=q[np.argsort(abs(np.log(u[q]/v)),kind='stable')[:10]]
  if len(q):own.append(h[j,:,c]);other.append(h[q,:,c].mean(0));lab.append(c)
 def metrics(z):return np.column_stack([z,z[:,3]-z[:,4],z[:,3]-z[:,6],z[:,3]-z[:,0]])
 x=metrics(np.array(own));z=metrics(np.array(other));t=metrics(h[targets,:,y[targets]]);assert len(lab)==[83,105][k]
 for j,tag in enumerate(['pair','u','e','u_angle','e_angle','add','add_angle','u-e','u-add','u-pair']):
  row=[k+1,tag,len(targets),len(lab),len(set(lab)),int(t[:,j].sum()/100),x[:,j].mean(),z[:,j].mean(),*ci(x[:,j]-z[:,j],np.array(lab))[:3],a['coverage'][sel,j].mean() if j<7 else 0];rows.append(row);print(*row[:6],np.round(row[6:],3))
table(A/'matched.csv',rows)
