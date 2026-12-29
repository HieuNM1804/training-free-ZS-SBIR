import numpy as np,hashlib,csv,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','contrast','effect','lo','hi','positive','classes']];scores=[['ext','gallery','sketch','mAP']];audit={}
for k in range(2):
 a=np.load(f'p865b{k}.npz');old=np.load(f'../P376/{k}.npz');y=a['y'];w=np.bincount(y);m=json.loads(P('../P630/expected.json').read_text())[k];assert np.array_equal(y,old['y']) and y.size==m['nq'] and str(a['code'])==sha('p865b.py') and all(str(a[s])==m[s] for s in ['gallery','model']) and max(a['checks'])<.00002
 v=a['ap'].astype('d').T*100;print(k+1,v.mean(1).round(5));sel=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[sel].sum(1)
 for i,x in enumerate(v):scores.append([k+1,['N50 photo 100','F49 photo 100','F49 photo 90','F49 drawing 90'][i//3],['N50','F49','N49'][i%3],x.mean()])
 errors=[float(v[i].mean()-b) for i,b in zip([4,7,10,11],[[76.721264,76.469405,76.251190,76.442223],[73.101203,73.457717,74.526757,75.321896]][k])];audit[k]=dict(errors=errors,max_kd=float(max(a['checks'])),n=len(y));assert max(map(abs,errors))<.01,errors
 for label,d in [('Zroute-Z',v[4]-v[0]),('sketch_only',v[1]-v[0]),('photo_only',v[3]-v[0]),('beta',v[7]-v[4]),('prompt',v[10]-v[7]),('natural_photo',v[8]-v[7]),('natural_drawing',v[11]-v[10]),('interaction',v[11]-v[10]-v[8]+v[7]),('P376-Z',v[11]-v[0]),('P376-route',v[11]-v[4])]:
  z=np.bincount(y,weights=d);ci=np.percentile(z[sel].sum(1)/den,[2.5,97.5]);rows.append([k+1,label,d.mean(),*ci,(z>0).sum(),len(w)]);print(label,np.round([d.mean(),*ci],3))
for name,l in [('scores',scores),('effects',rows)]:
 with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(l)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
