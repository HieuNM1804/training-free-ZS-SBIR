from audit import *
rows=[['ext','measure','quartile','n','mean','lo','hi','positive','classes','gain','loss']]
for k in range(2):
 a,z,p=[np.load(A.parent/f'P{n}/terms{k}.npz')for n in [571,572,567]];y=z['y'];g=a['g'];c=np.unique(y);N=[17100,12552][k]
 assert all(np.array_equal(p[n],z[n])for n in ['qsha','psha','y']) and np.array_equal(a['qsha'],z['qsha'])
 assert np.array_equal(z['x'][:,[0,3]],p['x'][:,[0,4]]) and z['check']==0
 b,u,v,w=z['x'].astype(float).T*100
 same=(b-u+v-w)/2;diff=(b-v+u-w)/2
 assert np.allclose(same+diff,b-w) and np.all(same[z['agree']==0]==0)
 groups=[np.array_split(np.flatnonzero(y==j)[np.argsort(g[y==j],kind='stable')],4)for j in c]
 for name,d in [('total',b-w),('same',same),('different',diff),('different_minus_same',diff-same),('interaction',b-u-v+w),('same_exposure_pct',100*z['agree']/N),('no_same_pct',100.*(z['agree']==0))]:
  vq=np.array([[d[ix].mean()for ix in group]for group in groups]);
  for t,tag in enumerate(['Q1','Q2','Q3','Q4','Q1-Q4']):
   x=vq[:,t] if t<4 else vq[:,0]-vq[:,3];cnt=sum(len(q[t]) if t<4 else len(q[0])+len(q[3])for q in groups);rows.append([k+1,name,tag,cnt,*ci(x,c)])
  print(k+1,name,'Q1..4',np.round(vq.mean(0),4),'Q1-Q4',np.round(rows[-1][4:7],4))
table(A/'effects.csv',rows)
