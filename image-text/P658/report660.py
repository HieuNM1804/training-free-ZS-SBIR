from audit import *
import hashlib
V=np.empty((83,2,9));AP=np.empty((83,32,4));rows=[['caliper','contrast','pairs','mean','lo','hi','wins','fold0','fold1']]
for k,h in enumerate(['d612128a294d7e62e234b644ae0de4d831edbc463d251a9af252209ac36ef9ef','d1ffd90ff8a561bbe4fb3bf71f2c9b153e5a2e9ad801865ea34f72c87b5c33f0']):
 p=A/f'd660{k}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 z=np.load(p);assert np.array_equal(z['ids'],np.arange(k,83,2));V[z['ids']]=z['v'];AP[z['ids']]=z['ap']
 assert np.allclose(z['v'][:,:,:3],np.load(A/f'd659{k}.npz')['v'][:,:,:3],atol=1e-10)
assert np.isfinite(V).all() and np.isfinite(AP).all() and np.max(abs(V[:,:,1]))<1e-8 and np.allclose(V[:,:,5:7],V[:,:,2:3]-V[:,:,3:5],atol=1e-10)
B=np.random.default_rng(42).integers(83,size=(10000,83));passed=True
for j,w in enumerate([1.05,1.01]):
 n=V[:,j,0];den=n[B].sum(1);assert den.min()>0
 for i,label in enumerate(['logDD','full','null_fixed','null_own','vs_fixed','vs_own','bias','raw'],1):
  v=V[:,j,i];d=v.sum()/n.sum();lo,hi=np.percentile(v[B].sum(1)/den,[2.5,97.5]);folds=[v[k::2].sum()/n[k::2].sum()for k in [0,1]];rows.append([w,label,n.sum(),d,lo,hi,(v>0).sum(),*folds]);print(w,label,int(n.sum()),np.round([d,lo,hi,*folds],8))
  if label in ('vs_fixed','vs_own'):passed&=lo>0 and min(folds)>0
table(A/'results660.csv',rows);print('gate',passed)
rows=[['ref','mAP','vsDD','lo','hi','wins','fold0','fold1']];x=AP.mean(1)*100
for i,name in enumerate(['DD','full','null_fixed','null_own']):
 d=x[:,i]-x[:,0];row=[name,x[:,i].mean(),*ci(d,np.arange(len(x)))[:4],d[::2].mean(),d[1::2].mean()];rows.append(row);print(name,np.round(row[1:],5))
table(A/'map660.csv',rows)
