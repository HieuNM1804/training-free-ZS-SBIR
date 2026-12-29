from audit import *
C=np.empty((83,32,4));V=np.empty((83,4,15))
for k in (0,1):
 z=np.load(A/f'p674{k}.npz');ids=z['ids'];assert np.array_equal(ids,np.arange(k,83,2));V[ids]=z['v'];C[ids]=z['checks'].reshape(-1,32,4)
 e=abs(C[ids,:,1]-np.load(A.parent/'P616'/f'ab622{k}.npz')['v'][...,0,0].reshape(-1,32));print('FP',e.mean(),e.max());assert e.mean()<1e-4
assert C[:,:,2:].max()<3e-5 and np.isfinite(V).all() and abs(V[:,:,1]).max()<1e-8
print('DD FP mean, max residual',C.mean((0,1)),C[:,:,2:].max())
rows=[['tolerance','positive','matches','metric','delta','lo','hi','positive_classes','classes_with_support']];b=np.random.default_rng(42).integers(83,size=(10000,83))
for h,M in enumerate(V.transpose(1,0,2)):
 n=M[:,0];den=n[b].sum(1);assert den.min()>0
 for j,tag in enumerate(['logDD','energy','skew','random_E','random_S','sketch_E','sketch_S','sketch_random_E','sketch_random_S','visual_E','visual_S','reverse_E','reverse_S','cosFP','E-rand','S-rand','E-sketch','S-sketch']):
  d=M[:,j+1] if j<14 else M[:,2+(j%2)]-M[:,4+(j-14)]
  u=d[b].sum(1)/den;r=[[5,1][h//2],['other','source'][h%2],int(n.sum()),tag,d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum()),int((n>0).sum())];rows.append(r)
  if h in [0,2] and tag not in ('logDD','sketch_random_E','sketch_random_S'):print(h,int(n.sum()),tag,np.round(r[4:7],7),r[-2])
table(A/'results674.csv',rows)
