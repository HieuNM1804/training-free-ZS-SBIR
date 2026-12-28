from audit import *
rows=[['split','mode','vs','group','term','n','impact','lo','hi','positive','classes','up','down']]
for k in (0,1):
 p=A.parent/'P488';prev=np.load(p/f'{k}.npz');now=np.load(A/f'axes{k}.npz');y=prev['y'];h=prev['hit'];s=now['scores'].astype(float)*100
 assert np.array_equal(y,now['y']) and np.array_equal(h,now['hit'])
 err=abs(prev['scores'][:,:,:3]-now['scores'][:,:,[0,4,8]]);print(k,'max endpoint drift',err.max());assert err.max()==0
 m,_,_=read(A.parent/f'P350/residual350a/{k}');known=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]>0
 for off in (0,9):
  mat=s[:,k,off:off+9].reshape(-1,3,3)
  for j in (0,2):
   x=mat[:,j,j];z=mat[:,1,1];order=.5*((mat[:,1,j]-x)+(z-mat[:,j,1]));mass=z-x-order
   for tag,group in [('all',np.ones(len(x),bool)),('stable',h[:,j]==h[:,1]),('unchanged_known',(h[:,j]==h[:,1])&known)]:
    for term,d in [('total',z-x),('order',order),('mass',mass),('order_mass',order-mass)]:
     row=[k+1,'fixed'if off else 'base','DD'if j==0 else 'self_in',tag,term,group.sum(),*ci(d*group,y)];rows.append(row)
     if j==0 and tag in ['all','stable']:print(*row[:6],np.round(row[6:9],5))
table(A/'effects.csv',rows)
