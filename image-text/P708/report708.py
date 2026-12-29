from audit import *
V=np.zeros((83,32,9));J=np.zeros((83,32,8));rows=[['arm','control','n','mAP','change','lo','hi','wins','classes','up','down']];g=[]
for k in range(2):
 z=np.load(A/f'p708{k}.npz');p=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']);err=abs(z['v'][:,0]-p['v'][0,:,0,0]);print('replay',err.mean(),err.max());assert err.mean()<.0002
 V[ids]=z['v'].reshape(-1,32,9);J[ids]=z['j'].reshape(-1,32,8)
assert np.isfinite(V).all() and np.isfinite(J).all() and (J[:,:,0]==0).all();x=V.reshape(-1,9)*100;y=np.arange(83).repeat(32);gap=J[:,:,6].flatten();names=['DD','first','raw_first','balanced_first','shuffle_first','uniform','raw','balanced','shuffle']
for a,b in [(0,0),(3,1),(3,2),(3,4),(7,0),(7,5),(7,6),(7,8)]:
 r=[names[a],names[b],len(y),x[:,a].mean(),*ci(x[:,a]-x[:,b],y)];rows.append(r);print(*r[:3],np.round(r[3:7],5))
 if (a,b) in [(3,2),(3,4),(7,6),(7,8)]:g.append(r[5]>0)
w=gap>1;assert w.any();r=['balanced_far','first',sum(w),x[w,3].mean(),*ci(x[w,3]-x[w,1],y[w])];rows.append(r);print(*r[:3],np.round(r[3:7],5));print('gate',g);table(A/'results708.csv',rows)
