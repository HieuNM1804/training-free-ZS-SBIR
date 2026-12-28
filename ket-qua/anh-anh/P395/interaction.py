from audit import *
rows=[['ext','contrast','n','change','lo','hi','npositive','nclasses','gain','loss']]
for k in range(2):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert np.array_equal(y,z['y']);a=z['scores'][:,k].astype(float)*100;g=z['gain'];assert np.isfinite(g).all() and g.shape==(len(y),3)
 q,u,c,p,sham,dd=a.T;assert np.allclose(x[:,1,0],q,atol=.002);assert np.max(g[:,1:])<.0002
 hi=np.zeros(len(y),bool)
 for cl in np.unique(y):
  idx=np.where(y==cl)[0];assert len(idx)==40;hi[idx[g[idx,0].argsort(kind='stable')[20:]]]=True
 print(k+1,'ratio quartiles',np.quantile(g[:,0],[.25,.5,.75]),'max errors',g[:,1:].max(0),'DD drift',np.max(np.abs(q-dd)))
 for name,e,I in [('total',u-q,y>=0),('content_share',.5*(u-p+c-q),y>=0),('position_share',.5*(u-c+p-q),y>=0),('position_vs_content',p-c,y>=0),('interaction',u+q-p-c,y>=0),('high',u-q,hi),('low',u-q,~hi),('high_minus_low',2*(u-q)*np.where(hi,1,-1),y>=0)]:
  val=ci(e[I],y[I]);rows.append([k+1,name,I.sum(),*val]);print(k+1,name,np.round(val[:3],4))
table(A/'interaction.csv',rows)
