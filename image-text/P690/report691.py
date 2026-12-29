from audit import *
V=np.empty((83,16,2,2,2))
for k in (0,1):
 z=np.load(A/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,np.arange(k,83,2));V[ids]=z['v'][:2,:,:2,0].reshape(2,len(ids),16,2,2).transpose(1,2,3,0,4)*100
assert abs(V[:,:,0,1]-V[:,:,1,1]).max()<1e-9 and np.isfinite(V).all()
rows=[['gallery','group','n','classes','better','both','gain_mean','gain_better','lo','hi','fraction_better','pp_mean_all','pp_better_all']]
b=np.random.default_rng(42).integers(83,size=(10000,83));ok=[]
for j,tag in enumerate(['all','other']):
 a=V[:,:,0,0,j];q=V[:,:,1,0,j];c=V[:,:,0,1,j];d=abs(a-q);h=np.maximum(a,q);g=c-h;m=c-(a+q)/2
 assert abs(m-g-d/2).max()<1e-9
 for name,w in [('all',d>=0),('near',d<=5),('mid',(d>5)&(d<=20)),('far',d>20),('weak',h<20),('near_weak',(d<=5)&(h<20)),('near_mid',(d<=5)&(h>=20)&(h<=80))]:
  n=w.sum(1);nc=(n>0).sum();den=n[b].sum(1);assert den.min()>0
  z=(w*g).sum(1)[b].sum(1)/den;r=[tag,name,n.sum(),nc,h[w].mean(),c[w].mean(),m[w].mean(),g[w].mean(),*np.percentile(z,[2.5,97.5]),(g[w]>0).mean(),(w*m).mean(),(w*g).mean()];rows.append(r);print(*r[:4],np.round(r[4:],3))
  if name in ['near','weak']:ok.append(nc>=42 and r[8]>0)
table(A/'results691.csv',rows);print(ok)
