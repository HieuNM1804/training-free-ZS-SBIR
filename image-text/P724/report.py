from audit import *
y=np.repeat(np.arange(83),32);o=np.zeros((83,32));v=np.zeros((83,32,13,3));a=np.zeros_like(v);r=np.zeros(v.shape[:-1]);rows=[['readout','group','contrast','baseline','change','low','high','wins','nc','gross_up','gross_down','local_shift','perm_shift','rev_shift']]
for k in (0,1):
 z=np.load(f'p724{k}.npz');w=np.load(f'../P690/p690{k}.npz');u=np.load(f'../P715/p715{k}.npz');I=z['ids'];assert np.array_equal(I,w['ids']) and u['hashes'][1]==z['hashes'][0] and z['ch']<1e-4 and z['err'].max()<2e-4
 o[I]=w['v'][0,:,0,0].reshape(-1,32);v[I]=z['ap'].reshape(-1,32,13,3);a[I]=z['shift'].reshape(-1,32,13,3);r[I]=z['delta'].reshape(-1,32,13)
print('replay',abs(o-v[:,:,0,0]).mean(),abs(o-v[:,:,0,0]).max(),'input',r[:,:,1:].mean());assert abs(o-v[:,:,0,0]).mean()<1e-4 and np.isfinite(a).all()
d=(o.reshape(-1,2)[:,1]-o.reshape(-1,2)[:,0]);weak=(np.column_stack([d,-d])>.20).flatten();assert weak.sum()==504
for j,n in enumerate(['DD','P376','native']):
 p=v[:,:,:,j].reshape(-1,13)*100;f=a[:,:,:,j].reshape(-1,13)[:,1:].reshape(-1,4,3);q=p[:,1:].reshape(-1,4,3)
 for gr,mask in [('all',y>=0),('weak',weak),('strong',weak.reshape(-1,2)[:,::-1].flatten())]:
  b=p[:,0];loc,pm,rev=q.mean(1).T
  for name,g in [('local',loc-b),('perm',pm-b),('reverse',rev-b),('local-perm',loc-pm),('local-reverse',loc-rev),('horizontal',q[:,:2,0].mean(1)-b),('vertical',q[:,2:,0].mean(1)-b)]:
   row=[n,gr,name,b[mask].mean(),*ci(g[mask],y[mask]),*f[mask].mean((0,1))];rows.append(row)
   if gr=='all' or (n=='P376' and name=='local'):print(n,gr,name,np.round(row[3:8],5),np.round(row[-3:],6)if name=='local'else '')
table(A/'result.csv',rows)
