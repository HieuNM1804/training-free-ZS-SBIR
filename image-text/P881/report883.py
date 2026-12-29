import numpy as np,hashlib,json,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
out=[['fold','metric','direction','independent','same_class','shared','effect','lo','hi','reuse','lo_reuse','hi_reuse','role0','role1','role2']];errors=[]
for k in [0,1]:
 a=np.load(f'p883{k}.npz');b=np.load(f'p882{k}.npz');x=a['v'];ids=a['ids'];assert np.array_equal(ids,b['ids']) and str(a['code'])==sha('p883.py') and str(a['features'])==str(b['features']);assert x.shape==(len(ids),3,2,2,3) and np.all(np.isfinite(x))
 err=abs(x[:,0]-b['cos2'][:,1:,:,:][:,:,:,[0,1,3]]).max();errors.append(err);assert err<1e-7,err
 y=ids//16;w=np.bincount(y//2);assert len(w)==42-k and min(w)>=15 and len(set(ids))==len(ids);i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[i].sum(1)
 def ci(d):
  z=np.bincount(y//2,weights=d);return [d.mean(),*np.percentile(z[i].sum(1)/den,[2.5,97.5])]
 for j,name in enumerate(['Gram','Fisher']):
  for h,way in enumerate(['N50-N49','F49-N49']):
   v=x[:,:,j,h];u=v.mean(1);r=[k,name,way,*u.mean(0),*ci(u[:,0]-u[:,1]),*ci(u[:,2]-u[:,0]),*(v[:,:,0]-v[:,:,1]).mean(0)];out.append(r);print(k,name,way,np.round(r[3:],6))
print('max errors',errors)
with open('roles.csv','w',newline='')as f:csv.writer(f).writerows(out)
P('manifest883.json').write_text(json.dumps(dict(errors=errors,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.csv','.npz','.py','.md'}}),indent=2))
