from audit import *
rows=[['split','effect','mean','lo','hi','wins','C','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');y=z['y'];q,o,p,n,r,s=z['scores'][:,k].astype(float).T*100
 assert np.max(z['gain'])<1e-5
 a,b=(o-q+n-p)/2,(p-q+n-o)/2
 assert np.allclose(a+b,n-q)
 for tag,t in [('order',a),('profile',b),('difference',o-p),('interaction',n-o-p+q)]:
  row=[k+1,tag,*ci(t,y)];rows.append(row);print(k+1,tag,np.round(row[2:5],5))
table(A/'effects.csv',rows)
