from audit import *
import hashlib
V=np.empty((83,2,9));names=['logDD','true','within','across','single','vs_within','vs_across','vs_single'];rows=[['caliper','method','pairs','delta','lo','hi','classes_positive','fold0','fold1']]
for k,sha in enumerate(['04154d3b247e295ab28090f76a040f0d524852f417edcb3f96a72ffc9ff9beca','ef10d102c7d98f5375445a6bd1542ce4888409aef173f22c8651cf255eec073e']):
 p=A/f'd658{k}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 z=np.load(p);assert np.array_equal(z['ids'],np.arange(k,83,2));V[z['ids']]=z['v']
assert np.isfinite(V).all() and np.max(abs(V[:,:,1]))<1e-8 and np.allclose(V[:,:,6:],V[:,:,2:3]-V[:,:,3:6],atol=1e-4)
B=np.random.default_rng(42).integers(83,size=(10000,83));passed=True
for j,w in enumerate([1.05,1.01]):
 n=V[:,j,0];den=n[B].sum(1);assert den.min()>0
 for i,label in enumerate(names,1):
  v=V[:,j,i];d=v.sum()/n.sum();lo,hi=np.percentile(v[B].sum(1)/den,[2.5,97.5]);folds=[v[k::2].sum()/n[k::2].sum()for k in [0,1]];rows.append([w,label,n.sum(),d,lo,hi,(v>0).sum(),*folds]);print(w,label,int(n.sum()),np.round([d,lo,hi,*folds],8))
  if label in ('vs_within','vs_across'):passed&=lo>0 and min(folds)>0
table(A/'results658.csv',rows);print('gate',passed)
