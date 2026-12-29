from audit import *
f=[np.load(A/f'ab620{k}.npz') for k in [0,1]]
y=np.concatenate([a['ids'] for a in f]);assert sorted(y)==list(range(83))
v=np.concatenate([a['rows'] for a in f],axis=1)[:,y.argsort()];assert v.shape==(2,83,8) and np.isfinite(v).all()
B=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['caliper','term','pairs','queries','delta','low','high','classes_positive']]
for e,a in zip([.005,.00125],v):
 n,d,g,h,j,k,l,t=a.T;assert n.min()>=0 and n.max()<=480 and t.max()<=32
 assert np.allclose(d-g,h,atol=1.e-4) and np.allclose(d-j,k,atol=1.e-4)
 print('bracket',e,int(n.sum()),int(t.sum()),n.sum()/(83*480))
 for term,x in zip(['peak','parallel','excess','reflected','vs_reflection','tangent'],[d,g,h,j,k,l]):
  r=x[B].sum(1)/n[B].sum(1);row=[e,term,int(n.sum()),int(t.sum()),x.sum()/n.sum(),*np.percentile(r,[2.5,97.5]),int((x>0).sum())];rows.append(row);print(term,np.round(row[4:7],7),row[-1])
table(A/'results620.csv',rows)
