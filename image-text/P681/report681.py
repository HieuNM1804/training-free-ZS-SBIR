from audit import *
v=np.zeros((83,32,2,6));d=np.zeros((83,7));labels=np.arange(83).repeat(32);names=['DD','local','cyclic','mass','normalized','reverse']
for k in (0,1):
 z=np.load(A/f'p681{k}.npz');p=np.load(A.parent/'P575'/f'd600{k}.npz');assert np.array_equal(z['ids'],p['ids']);ids=z['ids'];v[ids]=z['v'];d[ids]=z['d'];err=abs(v[ids,:,0,0]-p['ap'][:,:,:,1].reshape(-1,32));print('replay',err.mean(),err.max(),'algebra',z['e'],'independent',z['err'],'mass',np.percentile(z['mass'],[0,25,50,75,100]));assert err.mean()<0.0002 and z['e']<1e-10 and z['err']<1e-4
assert np.isfinite(v).all() and np.isfinite(d).all();v=v.reshape(-1,2,6)*100
rows=[['eval','arm','control','AP','change','lo','hi','wins','nc','up','down']];g=[]
for s in range(2):
 for a,c in [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(1,2),(1,3)]:
  r=[['all','other'][s],names[a],names[c],v[:,s,a].mean(),*ci(v[:,s,a]-v[:,s,c],labels)];rows.append(r);print(*r[:3],np.round(r[3:7],5),r[7]);
  if a==1:g.append(r[5]>0 and (c!=0 or r[4]>=1.5))
table(A/'results681.csv',rows);b=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['arm','pairs','mean_log_lift','lo','hi','wins']]
for label,x in zip(names,d[:,1:].T):
 r=[label,d[:,0].sum(),x.sum()/d[:,0].sum(),*np.percentile(x[b].sum(1)/d[b,0].sum(1),[2.5,97.5]),(x>0).sum()];rows.append(r);print('matched',*r)
 if label=='local':g.append(r[3]>0)
table(A/'matches681.csv',rows);print('gate',g)
