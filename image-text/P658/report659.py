from audit import *
import hashlib
V=np.empty((83,2,9));names=['logDD','full','diag','off','off_minus_diag','plain','lognorm','zero'];rows=[['caliper','method','pairs','delta','lo','hi','classes_positive','fold0','fold1']]
for k,sha in enumerate(['1fa1e5a48ef1412a78c2ed6d79269dd9b15ef4609ac6904c26c5bbae1c1a8104','19bbb39d19634a4646b5abacfca6fe2c33638e41d56b3a974c6fa44344bd9879']):
 p=A/f'd659{k}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 z=np.load(p);assert np.array_equal(z['ids'],np.arange(k,83,2));V[z['ids']]=z['v']
assert np.isfinite(V).all() and np.max(abs(V[:,:,1]))<1e-8 and np.allclose(V[:,:,2],V[:,:,3]+V[:,:,4],atol=1e-10)
B=np.random.default_rng(42).integers(83,size=(10000,83));passed=True
for j,w in enumerate([1.05,1.01]):
 n=V[:,j,0];den=n[B].sum(1);assert den.min()>0
 for i,label in enumerate(names,1):
  v=V[:,j,i];d=v.sum()/n.sum();lo,hi=np.percentile(v[B].sum(1)/den,[2.5,97.5]);folds=[v[k::2].sum()/n[k::2].sum()for k in [0,1]];rows.append([w,label,n.sum(),d,lo,hi,(v>0).sum(),*folds]);print(w,label,int(n.sum()),np.round([d,lo,hi,*folds],8))
  if label in ('off_minus_diag','off'):passed&=lo>0 and min(folds)>0
table(A/'results659.csv',rows);print('gate',passed)
