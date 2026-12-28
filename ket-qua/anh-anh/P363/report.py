from audit import A,read,ci,table,np
rows=[['split','cut','measure','contrast','n','value','lo','hi','positive','classes','up','down']]
for k in range(2):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P353/{k}.npz');m,y,_=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(y,z['y']) and np.array_equal(z['side'],old['side']) and z['gap'].max()<1e-5
 v=z['values'];n=len(y);assert np.isfinite(v).all() and v.shape==(n,24)
 E=v[:,:12].reshape(n,3,2,2);R=v[:,12:18].reshape(n,3,2);full=v[:,18:20];ok=v[:,20:].reshape(n,2,2).astype(bool)
 assert (E>=0).all() and E.max()<1.00001 and (R**2<=E.prod(2)+1e-8).all()
 for j,depth in enumerate(['all','100']):
  mask=ok[:,:,j].all(1);print(k+1,depth,'both/one/none',np.bincount(ok[:,:,j].sum(1),minlength=3)[::-1])
  for method,arr in [('energy',E.mean(2)[:,:,j]),('cross',R[:,:,j])]:
   a,b,c=arr.T;f=full[:,j] if method=='cross' else np.ones(n)
   for tag,data in [('encoder',a),('rotate',b),('text',c),('enc-rot',a-b),('enc-text',a-c),('outside_enc',f-a),('full',f)]:
    s=ci(data[mask]*100,y[mask]);rows.append([k+1,depth,method,tag,mask.sum(),*s]);
    if method=='cross' or tag in ('encoder','enc-text'):print(method,tag,np.round(s[:3],3))
table(A/'span.csv',rows)
