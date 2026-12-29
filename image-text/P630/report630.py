from audit import *
rows=[['split','method','AP','p200','delta_vs_DD','lo','hi','wins','classes','gross_up','gross_down']]
for k in [0,1]:
 z=np.load(A/f'd630{k}.npz');v=z['scores']*100;y=z['y'];assert v.shape==([1000,840][k],3,4) and np.isfinite(v).all();assert max(z['checks'])<2e-5
 for task,pairs in [('ab576',[(2,0),(3,1)]),('d575',[(0,0)])]:
  old=np.load(A.parent/'P575'/f'{task}{k}.npz');assert np.array_equal(z['idx'],old['idx']) and np.array_equal(y,old['y'])
  for i,j in pairs:
   d=abs(v[:,0,i]-old['scores'][:,0,j]*100);print(k,i,d.mean(),d.max());assert d.mean()<.01
 for i,n in enumerate(['DD','P376','CLIP','FP']):
  row=[k+1,n,v[:,0,i].mean(),v[:,1,i].mean(),*ci(v[:,0,i]-v[:,0,0],y)];rows.append(row);print(k,n,np.round(row[2:7],5))
table(A/'results630.csv',rows)
