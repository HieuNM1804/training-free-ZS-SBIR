from audit import A,read,ci,table,np
rows=[['split','depth','basis','group','n','value','lo','hi','wins','C','pos','neg']]
for k in range(2):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P363/{k}.npz');m,y,_=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(y,z['y']) and np.array_equal(z['side'],old['side']) and z['gap'].max()<1e-5
 v=z['contrib'];n=len(y);assert np.isfinite(v).all() and v.shape==(n,2,4,2)
 ok=old['values'][:,20:].reshape(n,2,2).astype(bool).all(1)
 diff=abs(v[:,0].sum(1)-old['values'][:,16:18]);print(k,'max error',diff.max(),diff.mean());assert diff.max()<1e-4
 for j,depth in enumerate(['all','100']):
  mask=ok[:,j];raw=v[mask,:,:,j]*100
  for name,x in [('true',raw[:,0]),('perm',raw[:,1]),('true-perm',raw[:,0]-raw[:,1])]:
   a,b,c,d=x.T
   for tag,data in [('sum',a+b+c+d),('pos_head',a),('pos_rest',b),('neg_head',c),('neg_rest',d),('neg-pos',c+d-a-b),('head_diff',c-a)]:
    s=ci(data,y[mask]);rows.append([k+1,depth,name,tag,mask.sum(),*s]);
    if (name=='true' and tag in ['pos_head','neg_head','neg-pos']) or tag=='sum': print(k+1,depth,name,tag,np.round(s[:3],3))
table(A/'parts.csv',rows)
