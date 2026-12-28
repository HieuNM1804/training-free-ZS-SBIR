from audit import *
rows=[['split','term','mean','lo','hi','wins','classes','gain','loss']]
for k,n in enumerate((14179,12694)):
 z=np.load(A.parent/f'P376/{k}.npz');y=z['y'];s=z['scores'].astype(float)[:,:,[0,2]];assert len(y)==n and np.isfinite(s).all()
 a,h,p=s.transpose(1,0,2);cnt=(200*p).round().astype(int);assert abs(200*p-cnt).max()<1e-4 and np.array_equal(cnt==0,h==0)
 p=cnt/200.;f=h*p;diff=lambda x:100*(x[:,1]-x[:,0]);u=diff(h-f);v=diff(f-a);assert np.max(abs(u+v-diff(h-a)))<1e-10
 print(k+1,'empty to nonempty / reverse',int(((cnt[:,0]==0)&(cnt[:,1]>0)).sum()),int(((cnt[:,0]>0)&(cnt[:,1]==0)).sum()))
 for name,d in [('all',diff(a)),('KD200',diff(h)),('F200',diff(f)),('P200',diff(p)),('depth',diff(h-a)),('normalization',u),('fixed_depth',v),('zero_cross',diff(h)*(cnt.min(1)==0)),('not_zero',diff(h)*(cnt.min(1)>0))]:
  val=ci(d,y);rows.append([k+1,name,*val]);print(k+1,name,np.round(val[:3],5))
table(A/'terms.csv',rows)
