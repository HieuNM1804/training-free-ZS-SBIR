from audit import *
y=np.arange(83).repeat(32); x=np.zeros((83,32,2,11))
for k in range(2):
 z=np.load(A/f'p682v{k}.npz');u=np.load(A/f'p681{k}.npz');ids=z['ids'];assert np.array_equal(ids,u['ids']);x[ids]=z['v'].reshape(len(ids),32,2,11)
 err=abs(x[ids,: ,0,:2]-u['v'][:,:,0,[0,5]]);print('AP replay',err.mean(),err.max());assert err.max()<1e-6
rows=[['scale','group','count_gain','count_loss','gain','loss','net','lo','hi','wins','n_classes','gross_up','gross_down']]
for i,name in enumerate(['raw','affine']):
 v=x[:,:,i].reshape(len(y),-1);assert v[:,-1].max()<(1.e-12 if not i else 3e-6)
 print(name,'AP',v[:,:2].mean(0)*100,'err',v[:,-1].max(),'residual_mean',v[:,-1].mean())
 for tag,w in [('near',v[:,2:6]),('far',v[:,6:10]),('all',v[:,2:6]+v[:,6:10])]:
  d=(w[:,1]-w[:,3])*100; r=[name,tag,int(w[:,0].sum()),int(w[:,2].sum()),w[:,1].mean()*100,-w[:,3].mean()*100,*ci(d,y)];rows.append(r);print(tag,r[2:4],np.round(r[4:9],6))
  if tag=='all': assert abs(d-100*(v[:,1]-v[:,0])).max()<0.0003
assert np.isfinite(x).all();table(A/'results682v.csv',rows)
