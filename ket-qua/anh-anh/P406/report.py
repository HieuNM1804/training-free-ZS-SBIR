from audit import *
rows=[['split','n','subset','oracle','dd','gap_to_80','gain','lo','hi','wins','classes','up','loss']]
for k in (0,1):
 z=np.load(A.parent/f'P376/{k}.npz');y=z['y'];s=z['scores'][:,k].astype(float)*100
 assert s.shape==([14179,12694][k],4) and np.isfinite(s).all() and s.min()>=0 and s.max()<=100
 mx=s.max(1);best=s==mx[:,None];print('unique winners',best[best.sum(1)==1].sum(0),'ties',sum(best.sum(1)>1))
 for name,ids in [('query49',[0,2]),('cls_fixed',[0,3]),('cls_natural',[1,2]),('all',[0,1,2,3])]:
  peak=s[:,ids].max(1);r=[k+1,len(y),name,peak.mean(),s[:,0].mean(),80-peak.mean(),*ci(peak-s[:,0],y)];print(name,np.round(r[3:9],6));rows.append(r)
table(A/'ceiling.csv',rows)
