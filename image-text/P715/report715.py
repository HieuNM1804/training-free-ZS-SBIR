from audit import *
S=np.empty((83,16,2,2,2,6));P=np.empty((83,16,2,2,6));ap=np.empty((83,16,2));rows=[['block','quantity','contrast','estimate','low','high','wins','classes','gross_up','gross_down']];g=[]
for k in (0,1):
 z=np.load(A/f'p715{k}.npz');p=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']) and z['err']<5e-5
 S[ids]=z['ref'].reshape(-1,16,2,2,2,6);P[ids]=z['photo'].reshape(-1,16,2,2,6);ap[ids]=p['v'][0,:,0,0].reshape(-1,16,2);print('relative error',z['err'])
assert np.isfinite(S).all() and np.isfinite(P).all();d=ap[:,:,1]-ap[:,:,0];use=abs(d)>.20;assert use.sum()==504
c=np.repeat(np.arange(83),16);y=c[use.flatten()]
for block in (11,12):
 for i,name in enumerate(['query_key','query_value','input_MHA','input_MLP','MHA_ratio','MLP_ratio']):
  x=S[:,:,:,block-11,:,i];z=P[:,:,block-11,:,i];a=x.mean(2);delta=x[:,:,:,0]-x[:,:,:,1];ws=(delta[:,:,0]-delta[:,:,1])*np.sign(d)
  for tag,v in [('sketch',a[:,:,0]),('photo',z[:,:,0]),('sketch_excess',a[:,:,0]-a[:,:,1]),('photo_excess',z[:,:,0]-z[:,:,1]),('difference',a[:,:,0]-a[:,:,1]-z[:,:,0]+z[:,:,1]),('weak-strong',ws[use])]:
   r=[block,name,tag,*ci(v.flatten()*(100 if i<4 else 1),y if tag=='weak-strong' else c)];rows.append(r)
   if i==2 and tag in ('difference','weak-strong'):g.append(r[4]>0)
   if tag in ['sketch','photo','difference','weak-strong'] and i in (2,4,5):print(*r[:3],np.round(r[3:6],5))
print('gate',g);table(A/'results715.csv',rows)
