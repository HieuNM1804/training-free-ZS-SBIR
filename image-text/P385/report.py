from audit import *
rows=[['ext','group','measure','n','change','lo','hi','classes_up','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');v=z['values'].astype(float)*100;old=np.load(A.parent/f'P370/{k}.npz');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][m['indices']];assert np.array_equal(y,z['y']) and np.array_equal(z['side'],old['side']) and np.array_equal(q['y'][m['indices']],y)
 a=old['values'][:,0].astype(float)*100;g=z['diag'];assert np.isfinite(g).all() and g.shape==(len(y),4,22)
 d=v[:,:,::-1]-v[:,:,::-1,:1];j=a.argmax(2);sel=np.broadcast_to(j[:,None,:],v.shape[:3]);own=v.argmax(3)
 pick=lambda ix:np.take_along_axis(d,ix[...,None],axis=3)[...,0].mean(2)
 C,P=pick(sel).T;cc,pp=pick(own).T;h=z['hit'].any(2)
 for nm,mask in [('deep',(r>512).all(1)),('outside',(r>32).all(1)),('covered',r[:,0]>0),('all',y==y)]:
  for name,eff in [('cls',C),('patch',P),('difference',P-C),('own_C',cc),('own_P',pp),('own_diff',pp-cc),('rad_C',g[:,0].mean(1)),('rad_P',g[:,1].mean(1)),('std_C',g[:,2].mean(1)),('std_P',g[:,3].mean(1))]:
   val=ci(eff[mask],y[mask]);rows.append([k+1,nm,name,mask.sum(),*val]);
   if nm=='deep' or nm=='covered' and name in ['difference','own_diff']:print(k+1,nm,name,np.round(val[:3],4))
  print(nm,mask.sum(),h[mask].sum(0))
table(A/'terms.csv',rows)
