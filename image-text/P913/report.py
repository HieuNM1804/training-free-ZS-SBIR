import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['Ext','group','n','metric','mean','lo','hi']];inputs={}
for k,n in enumerate([25,21]):
 a,b=[f'../P865/p865b{k}.npz',f'../P376/{k}.npz'];u=np.load(a);v=np.load(b);m=json.loads(P('../P865/manifest.json').read_text())['sha'];assert sha(a)==m[P(a).name] and sha(b)==json.loads(P('../P376/manifest.json').read_text())['sha256'][P(b).name];inputs.update({a:sha(a),b:sha(b)})
 y=u['y'];A=u['ap'].astype(float)*100;assert np.array_equal(y,v['y']) and len(y)==[14179,12694][k] and np.max(abs(A[:,11]/100-v['scores'][:,k,2]))<.002
 M=A.max(1);B=A[:,11];q=v['ranks'].min(1);assert np.array_equal(q==0,v['w']==-1) and sum(q>32)==[3253,3910][k];idx=np.random.default_rng(42).integers(n,size=(10000,n));den=np.bincount(y)[idx].sum(1)
 def emit(g,m,key,x):
  z=np.bincount(y,weights=m*x,minlength=n);row=[k+1,g,int(m.sum()),key,z.sum()/len(m),*np.percentile(z[idx].sum(1)/den,[2.5,97.5])];rows.append(row)
  if key in ['P376','oracle','loss','recover','remaining']:print(*row[:4],*np.round(row[4:],3))
 for key,x in [('P376',B),('DD',A[:,10]),('oracle',M),('onlyQ',A[:,9:].max(1)),('onlyP',A[:,2::3].max(1))]:emit('all',q>=0,key,x)
 for g,m in [('hard',M<50),('other',M>=50),('missing',q==0),('name32',(q>=1)&(q<=32)),('below',q>32),('after512',q>512)]:
  for key,x in [('loss',100-B),('recover',M-B),('remaining',100-M)]:emit(g,m,key,x)
  emit(g+'Hard',m&(M<50),'loss',100-B)
with open('bounds.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('inputs.json').write_text(json.dumps(inputs,indent=2))
