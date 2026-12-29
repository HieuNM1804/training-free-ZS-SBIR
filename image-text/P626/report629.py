from audit import *
x=np.empty((12,83,7));rows=[['eps','selection','pairs','nq','metric','delta','lo','hi','n_positive']]
for k in (0,1):
 z=np.load(A/f'd629{k}.npz');old=np.load(A/f'd628{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[:,z['ids']]=z['rows'];assert np.allclose(z['rows'][[1,7],:,:3],old['rows'][:,:,:3],atol=.00005)
assert np.allclose(x[4::6,:,0],x[5::6,:,0]);assert np.isfinite(x).all();b=np.random.default_rng(42).integers(83,size=(10000,83))
for j,v in enumerate(x):
 eps=[.005,.00125][j//6];name=['unconditional','self','partner','photo','common_self','common_partner'][j%6];n=v[:,0]
 for i,label in enumerate(['cos','PT','plain','shuffle','vs_shuffle'],1):
  y=v[:,i];z=y[b].sum(1)/n[b].sum(1);r=[eps,name,int(n.sum()),int(v[:,-1].sum()),label,y.sum()/n.sum(),*np.percentile(z,[2.5,97.5]),int((y>0).sum())];rows.append(r)
  if i in (1,2): print(*r[:5],np.round(r[5:],6))
table(A/'results629.csv',rows)
