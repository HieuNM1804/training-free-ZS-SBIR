from audit import *
rows=[['ext','group','measure','n','change','lo','hi','classes_up','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');v=z['values'].astype(float)*100;old=np.load(A.parent/f'P370/{k}.npz');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][m['indices']];assert np.array_equal(y,z['y']) and np.array_equal(z['side'],old['side']) and np.array_equal(q['y'][m['indices']],y)
 a=old['values'][:,0].astype(float)*100;err=abs(v[:,2]-a);print('drift',z['drift'],err.mean(),err.max());assert err.mean()<.02
 d=v[:,:,::-1]-v[:,:,::-1,:1];j=a.argmax(2);sel=np.broadcast_to(j[:,None,:],v.shape[:3]);own=v.argmax(3)
 pick=lambda ix:np.take_along_axis(d,ix[...,None],axis=3)[...,0].mean(2)
 C,P,B=pick(sel).T;cc,pp,bb=pick(own).T;g=(d.mean(3)).mean(2);u=(B+C-P)/2;t=(B+P-C)/2
 assert np.allclose(u+t,B);h=z['hit'].any(2)
 for nm,mask in [('deep',(r>512).all(1)),('outside',(r>32).all(1)),('covered',r[:,0]>0),('all',y==y)]:
  for name,eff in [('both',B),('cls',C),('patch',P),('share_C',u),('share_P',t),('difference',P-C),('interaction',B-C-P),('vs_uniform',P-C-g[:,1]+g[:,0]),('own_C',cc),('own_P',pp),('own_diff',pp-cc),('own_B',bb)]:
   val=ci(eff[mask],y[mask]);rows.append([k+1,nm,name,mask.sum(),*val]);
   if nm=='deep':print(k+1,name,np.round(val[:3],3))
  print(nm,mask.sum(),h[mask].sum(0))
table(A/'terms.csv',rows)
