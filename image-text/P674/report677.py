from audit import *
v=np.empty((83,6,11))
for k in (0,1):
 z=np.load(A/f'p677{k}.npz');p=np.load(A/f'p675{k}.npz');assert np.array_equal(z['ids'],p['ids']) and np.allclose(z['checks'],p['checks']) and np.array_equal(z['v'][:,:,0],p['v'][:,:,0]);v[z['ids']]=z['v']
 ref=np.load(A.parent/'P575'/f'd600{k}.npz')['ap'].reshape(-1,2)[:,::-1];err=abs(z['checks'][:,:2]-ref); print('DD FP replay',err.mean(0),err.max(0),ref.mean(0));assert err.mean()<1e-4
assert np.isfinite(v).all() and abs(v[:,:,1:3]).max()<1e-8
rows=[['scale','positive','pairs','coverage','metric','delta','lo','hi','classes_plus','classes_active']];b=np.random.default_rng(42).integers(83,size=(10000,83))
for h,M in enumerate(v.transpose(1,0,2)):
 n=M[:,0];den=n[b].sum(1);assert den.min()>0
 a,c,e,f,g,h0,j,k0=M[:,3:].T
 for name,d in zip(['same','other','iso_same','iso_other','patch_same','patch_other','same-other','corr_same-other','same_area','other_area','same_norm','other_norm'],[a,c,e,f,a-e,c-f,a-c,(a-e)-(c-f),g,h0,j,k0]):
  u=d[b].sum(1)/den;r=[[1,.5,2][h//2],['other','source'][h%2],int(n.sum()),n.sum()/2656/(1 if h%2 else 15),name,d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum()),int((n>0).sum())];rows.append(r)
  if h==0 or name=='patch_other': print(h,r[2],round(r[3],4),name,np.round(r[5:8],7),*r[-2:])
table(A/'results677.csv',rows)
