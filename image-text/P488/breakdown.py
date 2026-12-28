from audit import *
rows=[['split','control','group','n','classes','impact','lo','hi','absolute_gain','absolute_loss']]
for k in (0,1):
 m,y,x=read(A.parent/f'P350/residual350a/{k}');z=np.load(A/f'{k}.npz');s=z['scores'][:,k].astype(float)*100;h=z['hit'];assert np.array_equal(y,z['y']) and np.array_equal(x[:,1,0],s[:,0]);assert (z['gain'][:,[0,2]]==0).all()
 for j in (0,2):
  d=s[:,1]-s[:,j];v=[]
  for a,b in [(1,0),(0,1),(1,1),(0,0)]:
   mask=(h[:,j]==a)&(h[:,1]==b);impact=ci(mask*d,y);v.append(impact[0]);rows.append([k+1,['DD','','self_in'][j],str(a)+'to'+str(b),mask.sum(),len(np.unique(y[mask])),*impact[:3],*impact[-2:]])
  assert np.isclose(sum(v),d.mean());print(k+1,'vs',j,'loss entry both neither',np.round(v,4),'sum',round(sum(v),5),'stable',np.round(ci((h[:,1]==h[:,j])*d,y)[:3],4))
table(A/'breakdown.csv',rows)
