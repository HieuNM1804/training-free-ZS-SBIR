from audit import *
rows=[['ext','contrast','mean','lo','hi','wins','C','gain','loss']]
for k in range(2):
 a=np.load(A.parent/f'P540/terms{k}.npz');q=np.load(A.parent/f'P302/{k}.npz');y=a['y'];i=np.arange(len(y));h=a['proposals'];j=a['choice'][:,0];assert np.array_equal(q['group'],a['side']) and np.array_equal(y,q['y'][a['idx']])
 R=a['v'][:,:2,0,1:].astype(float).mean(1)*100;T=q['ap'][:,h,y[:,None]].astype(float).mean(0)*100;dd=a['v'][:,:2,0,0].astype(float).mean(1)*100;r=R.mean(1);t=T.mean(1);g=R[i,j]-r;u=T[i,j]-t
 for tag,x in [('dd',dd),('route',r),('word',t),('route-word',r-t),('route-dd',r-dd),('selector-route',g),('selector-word',u),('interaction',g-u),('vs-first',(R[i,j]-R[:,0])-(T[i,j]-T[:,0]))]:
  row=[k+1,tag,*ci(x,y)];rows.append(row);print(k+1,tag,np.round(row[2:5],3))
table(A/'uniform.csv',rows)
