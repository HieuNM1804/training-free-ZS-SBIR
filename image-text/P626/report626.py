from audit import *
v=np.empty((83,9,12))
for k in (0,1):
 z=np.load(A/f'd626v{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));v[z['ids']]=z['v']
 b=np.load(A.parent/'P616'/f'ab617{k}.npz')['v'][...,0,0].reshape(-1,32);err=100*abs(b-z['ap']);print('replication',err.mean(),err.max());assert err.mean()<.01
m=v.mean(0);print('mass',m[-1,0]/32);assert np.allclose(v[:,1]-v[:,2],v[:,3]);assert np.isfinite(v).all()
B=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['head','original_wrong','same','other','delta','lo','hi','norm_delta','disc','rms','norm_disc','length']]
for i in range(12):
 h=m[:,i];a=h[3]/h[8];s=h[5]/np.sqrt(h[6]);u=v[B,3,i].sum(1)/v[B,8,i].sum(1);r=[i,*(h[:3]/h[8]),a,*np.percentile(u,[2.5,97.5]),a/np.sqrt(h[6]),h[5],np.sqrt(h[6]),s,h[7]];rows.append(r);print(i,np.round(r[1:],5))
table(A/'results626.csv',rows)
