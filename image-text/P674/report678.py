from audit import *
v=np.empty((83,6,11))
for k in (0,1):
 z=np.load(A/f'p678{k}.npz');p=np.load(A/f'p677{k}.npz');assert np.array_equal(z['ids'],p['ids']) and np.allclose(z['checks'],p['checks']) and np.array_equal(z['v'][:,:,0],p['v'][:,:,0]);v[z['ids']]=z['v']
 err=abs(z['v'][:,:,4]+p['v'][:,:,4]);print('P677 replay, maximum sum error',err.max());assert err.max()<0.0002
assert np.isfinite(v).all() and abs(v[:,:,1:3]).max()<1e-8
rows=[['scale','positive','pairs','coverage','metric','delta','lo','hi','classes_plus','classes_active']];b=np.random.default_rng(42).integers(83,size=(10000,83))
for h,M in enumerate(v.transpose(1,0,2)):
 n=M[:,0];den=n[b].sum(1);assert den.min()>0
 metrics=['signed','square','positive','negative']; aa=M[:,3:7];bb=M[:,7:11]
 for prefix,U in [('within',aa),('otherclass',bb),('excess',aa-bb)]:
  assert abs(U[:,1]-U[:,2]-U[:,3]).max()<1e-4
  for name,d in zip(metrics,U.T):
   u=d[b].sum(1)/den;r=[[1,.5,2][h//2],['other','source'][h%2],int(n.sum()),n.sum()/2656/(1 if h%2 else 15),prefix+'_'+name,d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum()),int((n>0).sum())];rows.append(r)
   if h==0 or r[4]=='excess_square':print(h,r[2],r[4],np.round(r[5:8],7),*r[-2:])
table(A/'results678.csv',rows)
