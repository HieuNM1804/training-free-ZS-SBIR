import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','name','delta','lo','hi','positive','classes']];audit={}
for k in [0,1]:
 a=np.load(f'p869{k}.npz');r=np.load(f'../P864/p864{k}.npz');assert all(np.array_equal(a[t],r[t]) for t in ('y','idx'));assert str(a['code'])==sha('p869.py');y=a['y'];w=np.bincount(y);assert (w==40).all();i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));d=a['scores'][:,0].astype(float)*100;u,q,p,qr,qa,pr,pa=d.T
 audit[k]=dict(err=float(abs(u-r['scores'][:,0,0].astype(float)*100).max()),kd=float(a['checks'].max()));assert audit[k]['err']<.001 and audit[k]['kd']<2e-5
 def add(n,x):
  v=np.bincount(y,weights=x)/w;ci=np.percentile(v[i].mean(1),[2.5,97.5]);rows.append([k+1,n,x.mean(),*ci,int((v>0).sum()),len(w)]);print(k+1,n,np.round([x.mean(),*ci],4))
 for tag,c,r0,g in [('q',q,qr,qa),('p',p,pr,pa)]:
  add(tag,c-u);add(tag+'-radius',(r0-u+c-g)/2);add(tag+'-angle',(g-u+c-r0)/2)
 add('p-q',p-q);add('p-q-angle',(pa-pr+p-qa+qr-q)/2)
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.csv','.py','.npz','.md'}}),indent=2))
