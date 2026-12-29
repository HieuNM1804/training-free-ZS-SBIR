from pathlib import Path as P
import hashlib,csv,json,numpy as np
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','metric','direction','independent','other_source','other_class','shared_input','delta','lo','hi','shared_bias','lo','hi']];audit={}
for k in range(2):
 a=np.load(f'p881{k}.npz');b=np.load(f'p882{k}.npz');assert str(a['code'])==sha('p881.py') and str(b['code'])==sha('p882.py');assert all(np.array_equal(a[z],b[z])for z in ('ids','features'));idx=b['ids'];y=idx//16;classes=np.unique(y);assert np.array_equal(classes,np.arange(k,83,2)) and len(np.unique(idx))==len(y)
 x=b['cos2'].astype(float);assert x.shape==(len(y),3,2,4) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1+1e-6;w=np.array([sum(y==u)for u in classes]);assert w.min()>=2;i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[i].sum(1);audit[k]=[len(y),len(classes),int(min(w)),int(max(w)),float(a['runtime'])];print(k,audit[k])
 def ci(d):
  z=np.array([d[y==u].sum()for u in classes]);return [d.mean(),*np.percentile(z[i].sum(1)/den,[2.5,97.5])]
 for j,m in enumerate(['Euclid','Gram','Fisher']):
  for h,mode in enumerate(['N50-N49','F49-N49']):
   v=x[:,j,h];r=[k,m,mode,*v.mean(0),*ci(v[:,0]-v[:,1]),*ci(v[:,3]-v[:,0])];rows.append(r);print(m,mode,np.round(r[3:],5))
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
