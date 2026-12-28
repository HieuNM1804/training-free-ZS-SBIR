from audit import *
rows=[['ext','selector','metric','effect','lo','hi','wins','C','gain','loss']]
for k in (0,1):
 a=np.load(A.parent/f'P542/terms{k}.npz');y=a['y'];i=np.arange(len(y));m=a['proposals']==a['w'][:,None];v=a['v'][:,:2,0].astype(float)*100;d=v[:,:,0];R,M,C=np.split(v[:,:,1:],3,axis=2)
 for label,r in [('mass',M),('rest',C),('route',R)]:
  j=np.where(m[:,None],-1,r).argmax(2);assert not m[i[:,None],j].any();x,z,t=[(q[i,0,j[:,1]]+q[i,1,j[:,0]])*.5-d.mean(1)for q in [R,M,C]]
  for tag,col in [('full',x),('mass',z),('rest',t),('rest_phi',(x+t-z)/2)]:
   row=[k+1,label,tag,*ci(col,y)];rows.append(row);print(*row[:3],np.round(row[3:6],3))
 b=np.load(A.parent/f'P540/terms{k}.npz');assert np.array_equal(b['choice'],a['choice'])
 for label,j in [('uniform',None),('P538',a['choice'][:,0])]:
  R0,M0,C0=[q.mean(2) if j is None else q[i,:,j]for q in [R,M,C]]
  x,z,t=[(q-d).mean(1) for q in [R0,M0,C0]]
  for tag,col in [('full',x),('mass',z),('rest',t),('rest_phi',(x+t-z)/2)]:rows.append([k+1,label,tag,*ci(col,y)])
table(A/'transfer.csv',rows)
