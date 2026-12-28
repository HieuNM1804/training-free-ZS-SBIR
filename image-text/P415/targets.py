from audit import *
rows=[['split','group','n','nclass','dd','room','lo','hi','oracle4_gain','lo','hi']]
for k in (0,1):
 z=np.load(A.parent/f'P376/{k}.npz');y=z['y'];r=z['ranks'];s=z['scores'][:,k].astype(float)*100;dd=s[:,0];low=(r>32).all(1);missing=(r==0).all(1);hit=((r>0)&(r<=32)).any(1)
 assert np.all(low.astype(int)+missing+hit==1)
 for name,v in [('any4',hit),('missing',missing),('low',low),('mid',low&(r.min(1)<=512)),('deep',low&(r.min(1)>512))]:
  line=[k+1,name,v.sum(),len(np.unique(y[v])),dd[v].mean(),*ci(v*(100-dd),y)[:3],*ci(v*(s.max(1)-dd),y)[:3]];rows.append(line);print(*line[:6])
table(A/'targets.csv',rows)
