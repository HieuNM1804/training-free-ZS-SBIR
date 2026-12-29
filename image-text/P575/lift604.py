from audit import *
records=[['fold','method','same','wrong','ratio','mean_log_lift','lo','hi','rho']];groups=[['class','arm','same','wrong','log_ratio']];allids=[]
for k in [0,1]:
 z=np.load(A/f'd604{k}.npz');y=z['ids'];allids.extend(y);a,b=z['same'],z['wrong'];assert a.shape==b.shape==(len(y),3) and np.isfinite(a+b).all() and (np.minimum(a,b)>0).all() and np.isclose(z['sums'][1],z['sums'][2])
 for j,n in enumerate(['DD','matched','sham']):
  q=np.log(a/b);u=a[:,j].mean();v=b[:,j].mean();r=[k,n,u,v,u/v,*ci(q[:,j]-q[:,0],y)[:3],float(z['rho'])];records.append(r);print(k,n,np.round(r[4:],5))
  for i,h in enumerate(y):groups.append([h,n,a[i,j],b[i,j],q[i,j]])
 print('matched vs sham',np.round(ci(q[:,1]-q[:,2],y)[:3],5))
assert sorted(allids)==list(range(83));table(A/'d604.csv',records);table(A/'d604-classes.csv',groups)
