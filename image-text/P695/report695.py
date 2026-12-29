from audit import *
v=np.zeros((7,83,32,2,4));w=np.zeros((2,83,8));rows=[['support','arm','control','AP','delta','low','high','classes_up','classes','gross_up','gross_down','H16','H200','net_pairs']]
for k in (0,1):
 z=np.load(A/f'p695{k}.npz');p=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']);v[:,ids]=z['v'];w[:,ids]=z['ties'];r=abs(z['v'][0,:,:,:,0]-p['v'][0,:,:2,0].reshape(-1,32,2));print('replay',r.max(),z['checks']);assert r.max()<1e-8 and z['checks'].max()<1e-5
assert np.isfinite(v).all() and np.isfinite(w).all();y=np.arange(83).repeat(32);arms=['DD','P376','integral','shuffled','borrowed','isotropic','axis'];g=[]
for j,key in enumerate(['all','other']):
 u=v[:,:,:,j].reshape(7,-1,4)
 for a,c in [(0,0),(1,0),(2,0),(2,1),(2,3),(2,4),(2,5),(2,6),(3,0),(5,0),(6,0)]:
  diff=u[a]-u[c];r=[key,arms[a],arms[c],u[a,:,0].mean()*100,*ci(diff[:,0]*100,y),*diff[:,1:].sum(0)];rows.append(r);print(*r[:3],np.round(r[3:7],4),r[7]);
  if a==2 and c in (0,1,3,5):g.append(r[5]>0 and (j==1 or c>1 or r[4]>=1.5))
table(A/'results695.csv',rows);print('gate',g);b=np.random.default_rng(42).integers(83,size=(10000,83));t=[['eps','n','arm','vs_DD','lo','hi']]
for h,M in zip([.1,.05],w):
 n=M[:,0];den=n[b].sum(1);assert den.min()>0
 for i,a in enumerate(arms):
  d=100*(M[:,1+i]-M[:,1]);r=[h,n.sum(),a,d.sum()/n.sum(),*np.percentile(d[b].sum(1)/den,[2.5,97.5])];t.append(r)
  if i==2:print('near',r)
table(A/'ties695.csv',t)
