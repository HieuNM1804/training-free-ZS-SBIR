from audit import *
from data236 import read as old
rows=[['split','choices','subset','n','best_fixed','oracle','lo','hi','loss_share','recoverable']]
for k in [0,1]:
 m,y,x=read(A.parent/'P241/pair241a'/str(k)); _,yo,xx,h,t,*_=old(k);assert np.array_equal(y,yo)
 u,v,w=read(A/'med249a'/str(k));assert np.array_equal(y,v) and all(m[j]==u[j] for j in ['model','qsha','psha','gallery'])
 ref=x[:,4,0];assert np.abs(ref-w[:,1,0]).mean()<.01
 for name,z in [('P_route_native',x[:,[2,4],0]),('Q_route_native',x[:,[3,4],0]),('P_plus_prompt',np.column_stack([x[:,2,0],ref,w[:,2:,0]])),('P_prompt',w[:,1:,0])]:
  best=z.max(1)
  for group,g in [('all',y>=0),('low',ref<20),('mid',(ref>=20)&(ref<80)),('high',ref>=80),('miss',t&~h[:,0]),('hit',t&h[:,0])]:
   b=best[g];r=[k+1,name,group,g.sum(),z[g].mean(0).max(),*ci(b,y[g])[:3],np.mean((100-ref)*g),np.mean((best-ref)*g)];rows.append(r)
   if group=='all' or name=='P_plus_prompt':print(k+1,name,group,np.round(r[3:],3))
table(A/'side_bounds.csv',rows)
