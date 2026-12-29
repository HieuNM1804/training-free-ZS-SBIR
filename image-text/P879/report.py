import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','space','mode','unique_source','lo','hi','class','lo','hi','unstable','lo','hi','energy']];modes=['N50','N49','F49','remove','query','remove_nonlinear','query_nonlinear'];ap=[]
for k in range(2):
 a=np.load(f'p879{k}.npz');assert sha('p879.py')==str(a['code']) and np.array_equal(a['ids'],np.arange(k,83,2));K=len(a['ids']);g=np.random.default_rng(42);W=np.vstack([np.ones(K),np.eye(K)[g.integers(K,size=(10000,K))].sum(1)]);Z=K*K-(W*W).sum(1);assert Z.min()>0
 ap.extend(zip(a['ids'],*a['aps'].mean(1).T*100));print('fold',k,'reference AP',a['aps'].mean((0,1))*100)
 for tag in ['all','category','within']:
  for j,name in enumerate(modes):
   M=a[tag+'cross'][:,:,j].copy();np.fill_diagonal(M,0);cross=((W@M)*W).sum(1)/Z;diag,twin,other=(W@a[tag][:,j]/K).T;energy=diag-cross;assert min(energy)>0
   h=np.stack([twin-other,other-cross,diag-twin],1)/energy[:,None];assert np.max(abs(h.sum(1)-1))<1e-8;r=np.stack([h[0],*np.percentile(h[1:],[2.5,97.5],axis=0)],1).flatten();rows.append([k,tag,name,*r,energy[0]])
   if tag=='all' or (name in ('remove','query')and tag=='category'):print(k,tag,name,np.round(r[:6]*100,2))
for f,d in [('effects',rows),('reference_ap',[['class','N50','N49','F49']]+sorted(ap))]:
 with open(f+'.csv','w',newline='')as h:csv.writer(h).writerows(d)
P('manifest.json').write_text(json.dumps({p.name:sha(p)for p in P().iterdir()if p.suffix in {'.py','.npz','.md','.csv'}},indent=2))
