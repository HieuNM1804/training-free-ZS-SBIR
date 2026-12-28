from audit import *
rows=[['split','group','n','DD','key','change','lo','hi','contribution','lo','hi','up','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');y=z['y'];s=z['scores'][:,k].astype(float)*100;a,b=s[:,0],s[:,2];u,v=z['hit'][:,[0,2]].astype(bool).T;w=z['valid'].astype(bool)
 assert len(y)==[1000,840][k] and w.shape==u.shape and not ((u|v)&~w).any()
 groups={'missing':~w,'stayed':u&v,'entered':~u&v,'left':u&~v,'miss':w&~u&~v};assert np.all(sum(groups.values())==1)
 print('split',k+1)
 for name,m in groups.items():
  if not m.any(): continue
  d=b-a;row=[k+1,name,int(m.sum()),a[m].mean(),b[m].mean(),*ci(d[m],y[m])[:3],*ci(m*d,y)];print(name,int(m.sum()),np.round(row[3:11],4));rows.append(row)
 print('all',ci(b-a,y)[:3]);print('replay',abs(s[:,1]-a).max(),'isolation',z['gain'][3])
table(A/'groups.csv',rows)
