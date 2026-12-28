from audit import *
rows=[['split','pair','cut','subset','factor','n','base','dAP','lo','hi','wins','C','gain','loss']];hits=[['split','pair','k','old','new','entered','lost']]
for k in (0,1):
 m,y,x=read(A.parent/f'P350/residual350a/{k}');z=np.load(A/f'{k}.npz');assert np.array_equal(y,z['y']);a=z['scores'].astype(float).reshape(len(y),3,3,3)*100;assert np.array_equal(a[:,k,0,0],x[:,1,0]);s=np.load(A.parent/f'P374/{k}.npz')['scores'][:,0];hi=np.zeros(len(y),bool)
 for c in np.unique(y):
  ix=np.flatnonzero(y==c);hi[ix[s[ix].argsort(kind='stable')[20:]]]=True
 for i,j,nm in [(1,2,'exclude_cls'),(2,0,'query'),(1,0,'total')]:
  for r in (1,32):
   h=(z['ids'][:,:,:r]==z['w'][:,None,None]).any(-1);hits.append([k+1,nm,r,int(h[:,i].sum()),int(h[:,j].sum()),int((~h[:,i]&h[:,j]).sum()),int((h[:,i]&~h[:,j]).sum())]);
  for cut in (0,1):
   b=a[:,cut];d=b[:,j,j]-b[:,i,i];order=(d+b[:,j,i]-b[:,i,j])/2;weight=d-order
   for subset,I in [('all',y>=0),('high',hi),('low',~hi)]:
    for term,f in [('total',d),('order',order),('weights',weight),('diff',order-weight)]:
     val=ci(f[I],y[I]);rows.append([k+1,nm,cut,subset,term,I.sum(),b[I,i,i].mean(),*val]);
     if cut==k and subset=='all':print(k+1,nm,term,np.round([b[I,i,i].mean(),*val[:3]],4))
  print(hits[-2:]);
table(A/'terms.csv',rows);table(A/'hits.csv',hits)
