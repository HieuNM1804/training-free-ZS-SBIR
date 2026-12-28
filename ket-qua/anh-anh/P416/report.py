from audit import *
rows=[['split','group','N','C','DD','forced','optional','forced_delta','lo','hi','room','lo','hi','half_DD','half_opposite','half_gain','lo','hi','half_shuffled','cross_minus_shuffled','lo','hi','win_both','stable_top']]
for k in (0,1):
 q,l,s=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];r=s['ranks'];y=s['y'];h=q['h'];n=len(y);idx=np.arange(n);w=q['w'][y]
 assert all(np.array_equal(y,t['y'])for t in (q,l)) and np.array_equal(w,s['w'])
 assert h.shape==(n,32) and len(y)==[14179,12694][k]
 dd=s['scores'][:,k,0].astype(float)*100;oracle=q['v'][:,2].astype(float)*100
 low=(r>32).all(1);assert not (h[low]==w[low,None]).any()
 x=l['x'].astype(float)*100;ap=l['ap'][:,h,y[:,None]];z=np.take_along_axis(ap[::-1],ap.argmax(-1)[...,None],axis=-1)[:,:,0]*100
 assert np.allclose(z,x[:,:,3],atol=.0001) and np.isfinite(z).all()
 diff=z-x[:,:,0];both=(diff>0).all(0);agree=ap.argmax(2)[0]==ap.argmax(2)[1];d=diff.mean(0);control=z.mean(0)-x[:,:,4].mean(0)
 for name,m in [('low',low),('mid',low&(r.min(1)<=512)),('deep',low&(r.min(1)>512)),('missing',(r==0).all(1))]:
  delta=m*(oracle-dd);optional=delta.clip(min=0);summ=lambda t:ci(t[m],y[m])[:3]
  row=[k+1,name,int(m.sum()),len(np.unique(y[m])),dd.mean(),dd.mean()+delta.mean(),dd.mean()+optional.mean(),*ci(delta,y)[:3],*ci(optional,y)[:3],x[:,m,0].mean(),z[:,m].mean(),*summ(d),x[:,m,4].mean(),*summ(control),both[m].mean()*100,agree[m].mean()*100]
  rows.append(row);print(k+1,name,row[2],np.round(row[4:],4))
table(A/'reserve.csv',rows)
