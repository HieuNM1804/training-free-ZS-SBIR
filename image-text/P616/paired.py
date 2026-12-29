from audit import *
ids=[];stats=[];targets=[]
for k in (0,1):
 z=np.load(A/f'ab616{k}.npz');b=np.load(A.parent/f'P575/d599{k}.npz');assert np.array_equal(z['ids'],b['ids']);ids.extend(z['ids']);stats.append(z['stats']);targets.append(b['ap'])
assert sorted(ids)==list(range(83))
x=np.concatenate(stats)[np.argsort(ids)];ap=np.concatenate(targets)[np.argsort(ids)].astype(float)*100
assert x.shape==(83,16,2,6) and ap.shape==(83,16,2,2) and np.isfinite(x).all()
sign=np.sign(x[:,:,0]-x[:,:,1]);y=np.broadcast_to(np.arange(83)[:,None],sign.shape[:2]);rows=[['method','stat','group','pairs','difference','lo','hi','classes','total_classes','gain','loss']]
for k,method in enumerate(['FP','DD']):
 for j,name in enumerate(['max_angle','max_norm','concentration','sum_angle','perpendicular','min_parallel']):
  for group,ok in [('all',sign[:,:,j]!=0),('norm_disagrees',sign[:,:,j]*sign[:,:,1]<0)]:
   if j and group!='all':continue
   v=(ap[:,:,0,k]-ap[:,:,1,k])*sign[:,:,j];r=[method,name,group,int(ok.sum()),*ci(v[ok],y[ok])];rows.append(r);print(*r[:4],np.round(r[4:8],3))
table(A/'results.csv',rows)
