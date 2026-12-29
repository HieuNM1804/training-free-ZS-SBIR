from audit import *
rows=[['split','group','count','mean_ap','lost_points','gain_best4','low','hi','max_points','rescued','top200_reordered']];tot=[]
for k,n in enumerate([14179,12694]):
 z=np.load(f'../P376/{k}.npz');s=z['scores'].astype('f8');y=z['y'];assert len(y)==n and np.isfinite(s).all();v=s[:,k,:]*100;p=v[:,2];best=v.max(1);H=np.rint(s[:,2]*200).astype(int);assert abs(H-s[:,2]*200).max()<1e-4 and ((s[:,1]==0)==(H==0)).all();h=H[:,2];zero=h==0;assert np.allclose(p.mean(),[76.44222325,75.32189566][k]);print(k+1,'all',p.mean(),best.mean(),ci(best-p,y)[:5]);print('needed AP on zero',p[zero].mean()+(80-p.mean())/zero.mean());print('no hit all four',np.all(H==0,1).sum(),'hit among others',((H.max(1)>0)&zero).sum());print('mean p200',h.mean()*.5)
 for label,g in [('all',h>=0),('none',zero),('1-20',(h>0)&(h<=20)),('21-100',(h>20)&(h<=100)),('101-199',(h>100)&(h<200)),('all200',h==200),('common_none',H.max(1)==0),('some',h>0)]:
  loss=(100-p)*g;d=(best-p)*g;reorder=100*((h>0)-s[:,1,2])*g;row=[k+1,label,g.sum(),p[g].mean(),loss.mean(),*ci(d,y)[:3],(p+d).mean(),(g&zero&(H.max(1)>0)).sum(),reorder.mean()];rows.append(row);print(label,np.round(row[2:],4))
 masks=[(h==0),(h>0)&(h<=20),(h>20)&(h<=100),(h>100)&(h<200),h==200];assert np.all(np.sum(masks,axis=0)==1);assert abs(sum(((100-p)*g).mean()for g in masks)-(100-p.mean()))<1e-7
 for i in np.unique(y):
  g=y==i;tot.append([k+1,i,g.sum(),p[g].mean(),best[g].mean(),(zero&g).sum(),((H.max(1)==0)&g).sum()])
table(A/'ceilings731.csv',rows);table(A/'byclass731.csv',[['split','class','n','ap','oracle','nohit','common_nohit'],*tot])
