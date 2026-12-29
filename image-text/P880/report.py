from pathlib import Path as P
import hashlib,csv,numpy as np,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','estimate','gain_pct','lo','hi','cosine','norm_ratio','cross_gain_pct','lo','hi']]
for k in range(2):
 a=np.load(f'p880{k}.npz');assert sha('p880.py')==str(a['code']) and np.array_equal(a['ids'],np.arange(k,83,2));assert a['checks'].max()<1e-8
 s=a['stats'].astype(float);assert np.isfinite(s).all() and s.shape==(42-k,16,5,3);w=s.mean(1);idx=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));u=np.concatenate([w.mean(0,keepdims=True),w[idx].mean(1)],axis=0);e,d,m=u.transpose(2,0,1);assert np.allclose(e,e[:,0:1]+m-2*d)
 def ci(x):return [x[0],*np.percentile(x[1:],[2.5,97.5])]
 for j,n in enumerate(['null','diagonal','full','shuffled','oracle_direction']):
  g=ci(100*(1-e[:,j]/e[:,0]));cos=d[0,j]/np.sqrt(m[0,j]*e[0,0]) if j else np.nan;v=np.sqrt(m[0,j]/e[0,0]);b=ci(100*(e[:,j]-e[:,2])/e[:,0]);rows.append([k,n,*g,cos,v,*b]);print(k,n,np.round([*g,cos,v,*b],4))
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps({p.name:sha(p)for p in P().iterdir()if p.suffix in {'.py','.npz','.md','.csv'}},indent=2))
