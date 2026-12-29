from audit import *
rows=[['split','event','observed','expected','excess_pp','lo','hi','wins','classes','lost_points','share','n_absent','n_gt512','n_within32']];stats=[]
for k,n in enumerate([14179,12694]):
 z=np.load(f'../P376/{k}.npz');v=z['scores'].astype(float);y=z['y'];p=v[:,k,:];r=z['ranks'];h=np.rint(200*v[:,2,:]);assert len(y)==n and set(np.unique(y))==set(range([25,21][k]));assert (h==0).sum(0)[2]==[997,671][k]
 for name,M in [('zero200',h==0),('below20',p<.2),('minority200',h<=100),('below50',p<.5)]:
  m=M.all(1);ex=np.zeros(n)
  for j in np.unique(y):
   a=y==j;ex[a]=M[a].mean(0).prod();stats.append([k+1,name,j,a.sum(),m[a].sum(),ex[a].sum()])
  loss=(1-p[:,2])*m;u=[k+1,name,m.sum(),ex.sum(),*ci((m-ex)*100,y)[:5],100*loss.mean(),loss.sum()/(1-p[:,2]).sum(),(m&(r[:,2]<=0)).sum(),(m&(r[:,2]>512)).sum(),(m&(r[:,2]>0)&(r[:,2]<=32)).sum()];rows.append(u);print(*u[:2],np.round(u[2:],4))
 assert ((v[:,1]==0)==(h==0)).all()
 for j in [0,1,2,3]:
  m=h[:,j]==0; print(k,j,m.sum(),(m&(h[:,2]==0)).sum())
table(A/'overlap732.csv',rows);table(A/'perclass732.csv',[['split','event','class','count','observed','null'],*stats])
