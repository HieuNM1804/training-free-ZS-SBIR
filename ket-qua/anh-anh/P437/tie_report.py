from audit import *
rows=[['split','tie','role','n','hit','enter','lost','net','share_enter','share_lost','share_stay','share_miss','lo_enter','hi_enter','lo_miss','hi_miss']]
for k in range(2):
 z=np.load(A/f'{k}.npz');e=np.load(A/f'ties{k}.npz');r=e['r'];y=z['y'];s=z['scores'][:,k,:].astype(float)*100
 assert np.array_equal(z['ranks'],r[:,0]) and np.array_equal(y,e['y']) and np.all((r[:,0]<=r[:,2])&(r[:,2]<=r[:,1]))
 for j,name in enumerate(('optimistic','pessimistic','stable_id')):
  h=(r[:,j]>0)&(r[:,j]<=32);base=h[:,0]
  for u,role in enumerate(('sum','mean','sham'),1):
   d=s[:,u]-s[:,0];v=h[:,u];enter=v&~base;lost=base&~v;cs=[ci(d*b,y)[:3] for b in (enter,lost,base&v,~base&~v)]
   assert abs(sum(t[0] for t in cs)-d.mean())<1e-9
   row=[k+1,name,role,len(d),int(v.sum()),int(enter.sum()),int(lost.sum()),int(v.sum()-base.sum()),*[t[0] for t in cs],*cs[0][1:],*cs[3][1:]];rows.append(row)
   if u==1:print(row[:8],np.round(row[8:],5))
 print('ties crossing 32', ((r[:,0]<=32)&(r[:,1]>32)).sum(0))
table(A/'tie_report.csv',rows)
