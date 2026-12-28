from audit import *
rows=[['P','split','scope','size','n','dd','actual_gain','room','lo','hi','ceiling','required_global','required_outside']]
for p in (376,414):
 for k in (0,1):
  z=np.load(A.parent/f'P{p}/{k}.npz');y=z['y'];s=z['scores'][:,k].astype(float)*100;x=s[:,0];n=len(y);assert np.isfinite(s).all() and x.min()>=0 and x.max()<=100
  if p==376:
   r=z['ranks'];hits=(r>0)&(r<=32);absent=(r==0).all(1);assert np.array_equal(absent,(r==0).any(1))
  else:hits=z['hit'].astype(bool)
  u,v=hits[:,0],hits[:,2];sets={'entered':v&~u,'either':u|v}
  if p==376:sets.update(any4=hits.any(1),any4_or_absent=hits.any(1)|absent)
  for tag,m in sets.items():
   room=ci((100-x)*m,y)[:3];cap=x.mean()+room[0];need=max(0.,80-cap);outside=need/(1-m.mean());obs=np.mean(m*(s[:,2]-x));assert abs(cap-np.where(m,100,x).mean())<1e-8
   rows.append([p,k+1,tag,m.sum(),n,x.mean(),obs,*room,cap,need,outside]);print(p,k+1,tag,m.sum(),np.round([obs,cap,need,outside],5))
table(A/'bounds.csv',rows)
