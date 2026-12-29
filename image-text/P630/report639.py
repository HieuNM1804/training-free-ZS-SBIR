from audit import *
v=np.empty((83,16,3))
for k in range(2):
 z=np.load(A/f'd639{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));v[z['ids']]=z['p']
assert np.isfinite(v).all();B=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['stat','average','lo','hi']]
def add(n,a,b):
 r=[n,float(a),*np.percentile(b,[2.5,97.5])];rows.append(r);print(n,np.round(r[1:],6))
for name,x in [('sketch',v[:,:,:2]),('photo',v[:,:,2:])]:
 c=x.mean((1,2));s=x.mean(2);var=(x**2).mean((1,2));V=var.mean()-c.mean()**2;VV=var[B].mean(1)-c[B].mean(1)**2
 add(name,c.mean(),c[B].mean(1));add(name+'_class',c.var()/V,c[B].var(1)/VV);add(name+'_source',s.var(1).mean()/V,s.var(1)[B].mean(1)/VV);d=x.var(2).mean(1);add(name+'_residual',d.mean()/V,d[B].mean(1)/VV)
for group,i,j in [('two_sketches',v[:,:,0],v[:,:,1]),('sketch_photo',v[:,:,:2].mean(2),v[:,:,2])]:
 for k in [0,1]:
  a=np.arange(k,83,2);inds=a[np.random.default_rng(42).integers(len(a),size=(10000,len(a)))]
  def corr(idx):
   x=i-i.mean(1,keepdims=True);y=j-j.mean(1,keepdims=True);return (x*y).sum(1)[idx].sum(-1)/np.sqrt((x*x).sum(1)[idx].sum(-1)*(y*y).sum(1)[idx].sum(-1))
  add(group+str(k),corr(a),corr(inds))
table(A/'results639.csv',rows)
