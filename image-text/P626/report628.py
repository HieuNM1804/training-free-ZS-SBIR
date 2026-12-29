from audit import *
x=np.empty((2,83,12));rows=[['eps','n','queries','field','delta','lo','hi','positive']]
for k in (0,1):
 z=np.load(A/f'd628{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[:,z['ids']]=z['rows'];print(z['perm'])
assert np.isfinite(x).all();b=np.random.default_rng(42).integers(83,size=(10000,83))
for eps,v in zip([.005,.00125],x):
 n=v[:,0];assert n.sum()>1000
 for i,label in enumerate(['cos','PT','plain','shuffle','vs_shuffle','power','raw','cyclic','vs_cyclic','vs_plain'],1):
  y=v[:,i];z=y[b].sum(1)/n[b].sum(1);r=[eps,int(n.sum()),int(v[:,-1].sum()),label,y.sum()/n.sum(),*np.percentile(z,[2.5,97.5]),int((y>0).sum())];rows.append(r);print(r[:4],np.round(r[4:],7))
table(A/'results628.csv',rows)
