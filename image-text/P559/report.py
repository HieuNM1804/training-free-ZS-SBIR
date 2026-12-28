from audit import *
rows=[['ext','condition','measure','n','mean','lo','hi','classes_pos','classes','gain','loss']]
for k in [0,1]:
 old=np.load(A.parent/f'P558/terms{k}.npz');z=np.load(A/f'terms{k}.npz');y=z['y'];assert np.array_equal(y,old['y'])
 hit=old['scores'][:,2,:2].astype(bool);fix=~hit[:,0]&hit[:,1];lost=hit[:,0]&~hit[:,1];v=z['values'].astype(float)
 assert v.shape==(len(y),2,6) and np.isfinite(v).all() and (v[:,:,0]>0).all()
 s,c,a,h,t,u=v.transpose(2,0,1);gap=np.log(s[:,0]/s[:,1]);da=a[:,0]-a[:,1];dh=h[:,0]-h[:,1];new=gap+da+dh
 pair=np.load(A/f'winner{k}.npz');ix=pair['ids'];assert np.array_equal(ix,np.flatnonzero(fix|lost))
 assert np.array_equal(pair['runs'][:,:2],hit[ix]) and np.array_equal(pair['y'],y)
 print('Old-pair exceptions',k+1,((new[ix]>0)!=hit[ix,1]).sum())
 full=v.copy();full[ix]=pair['values']
 def factors(V):
  s,c,a,h,t,u=V.transpose(2,0,1);return c,np.log(s[:,0]/s[:,1]),a[:,0]-a[:,1],h[:,0]-h[:,1],t,u
 c,gap,da,dh,t,u=factors(full);new=gap+da+dh
 assert np.all(new[lost]<=2e-4) and np.all(new[fix]>=-2e-4)
 assert np.all(gap[lost]>=-2e-4) and np.all(gap[fix]<=2e-4)

 for name,m in [('all',y>=0),('correct',hit[:,0]),('wrong',~hit[:,0]),('lost',lost),('fixed',fix)]:
  c,gap,da,dh,t,u=factors(full if name in ('lost','fixed') else v)
  vals=[('PminusN_repetition',100*(c[:,0]-c[:,1])),('dd_log_ratio',gap),('distinct_log_change',da),('photo_log_change',dh),('conditional_percent_positive',t[:,0]*100),('conditional_percent_negative',t[:,1]*100),('sham_positive',100*u[:,0]),('sham_negative',100*u[:,1]),('corrected_diff',100*(t[:,0]-t[:,1]-u[:,0]+u[:,1])),('flip_due_to_repetition',100*((gap+da<0)!=hit[:,0].__invert__())),('flip_due_to_mass',100*((gap+dh<0)!=hit[:,0].__invert__()))]
  print(k+1,name,m.sum(),np.round([x[m].mean() for _,x in vals],4))
  for key,x in vals:rows.append([k+1,name,key,int(m.sum()),*ci(x[m],y[m])])
 print('ap wins',old['checks'])
table(A/'diagnosis.csv',rows)
