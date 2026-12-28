from audit import *
rows=[['ext','measure','quartile','n','mean','lo','hi','positive','classes','gain','loss']]
for k in (0,1):
 a,z,p=[np.load(A.parent/f'P{n}/terms{k}.npz') for n in (571,573,572)]
 y=z['y'];g=a['g'];c=np.unique(y);N=[17100,12552][k]
 assert all(np.array_equal(z[t],p[t]) for t in ['qsha','psha','y']) and str(a['qsha'])==str(z['qsha'])
 assert np.array_equal(z['x'][:,[0,3]],p['x'][:,[0,2]]) and np.array_equal(z['agree'][:,0],p['agree']) and z['check']==0
 b,u,v,w=z['x'].astype(float).T*100
 boost=(b-u+v-w)/2;veto=(b-v+u-w)/2
 assert np.allclose(boost+veto,b-w) and np.all(z['agree'].sum(1)<=N)
 groups=[np.array_split(np.flatnonzero(y==j)[np.argsort(g[y==j],kind='stable')],4) for j in c]
 for name,d in [('total',b-w),('boost',boost),('veto',veto),('boost_minus_veto',boost-veto),('interaction',b-u-v+w),('boost_pct',100*z['agree'][:,1]/N),('veto_pct',100*z['agree'][:,2]/N)]:
  x=np.array([[d[ix].mean() for ix in blocks] for blocks in groups]);
  for i,t in enumerate(['Q1','Q2','Q3','Q4','Q1-Q4']):
   vq=x[:,i] if i<4 else x[:,0]-x[:,3];n=sum(len(ix[i]) if i<4 else len(ix[0])+len(ix[3]) for ix in groups);rows.append([k+1,name,t,n,*ci(vq,c)])
  print(k+1,name,np.round(x.mean(0),4),np.round(rows[-1][4:7],4))
table(A/'effects.csv',rows)
