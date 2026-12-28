from audit import *
from math import comb
rows=[['ext','group','metric','n','mean','lo','hi','classes_up','classes','gain','loss']]
for k in range(2):
 a=np.load(A.parent/f'P539/terms{k}.npz');b=np.load(A.parent/f'P540/terms{k}.npz');y=a['y'];assert all(np.array_equal(a[f],b[f]) for f in ('idx','qsha','psha','y','choice'))
 v=100*a['scores'][:,k].astype(float);assert np.array_equal(v,100*b['v'][:,2,0].astype(float));dd=v[:,0];x=np.sort(v[:,1:]);best=x[:,-1];h=100*b['v'][:,:2,0,1:].astype(float);ddh=100*b['v'][:,:2,0,0].astype(float).mean(1)
 for name,g in [('all',y>=0),('chance5',best>=dd+5)]:
  def save(label,value):
   row=[k+1,name,label,int(g.sum()),*ci(value[g],y[g])];rows.append(row)
   if label in ['within1','only1','five','second-dd','oracle4','held4','held32','oracle32','held32-dd','second']: print(*row[:4],np.round(row[4:7],3))
  within=(x>=best[:,None]-1).sum(1);save('within1',within);save('only1',100.*(within==1));save('five',(x>=dd[:,None]+5).sum(1));save('second-dd',x[:,-2]-dd);save('second',x[:,-2]);save('dd',dd)
  for size in [1,2,4,8,16,32]:
   p=np.array([comb(j,size-1)/comb(32,size)for j in range(32)]);assert abs(p.sum()-1)<1e-10
   c=np.sort(h,axis=2);L=(c[:,:,:,None]<h[:,:,None,:]).sum(2);R=(c[:,:,:,None]<=h[:,:,None,:]).sum(2);F=np.r_[0.,p.cumsum()];prob=(F[R]-F[L])/(R-L);assert np.allclose(prob.sum(-1),1)
   held=(prob*h[:,::-1]).sum(-1).mean(1);save('oracle'+str(size),x@p);save('held'+str(size),held);save('held'+str(size)+'-dd',held-ddh)
table(A/'size.csv',rows)