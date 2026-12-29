from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','contrast','metric','mean','lo','hi','positive','classes']];audit={}
for k in range(2):
 a=np.load(f'p886{k}.npz');b=np.load(f'../P884/p884{k}.npz');assert all(np.array_equal(a[z],b[z])for z in ('ids','ap')) and sha('p886.py')==str(a['code']);idx=a['ids'];w=np.bincount(idx//32);assert (w>=15).all() and len(w)==42-k
 v=a['vals'];pos,neg,null,loss,co,alt,inv,both,all3,one=v.transpose(2,0,1);tr=a['trans'];e1=abs((pos+neg)/200-b['stats'][1,:,0].diagonal(axis1=1,axis2=2)).max();e2=abs(loss+a['ap'].mean(1)-1).max();e3=abs(tr.sum(2)+np.diff(loss,axis=1)).max();audit[k]=[float(e1),float(e2),float(e3),float(a['kd'].max()),str(a['source'])];assert max(audit[k][:4])<2e-5
 i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[i].sum(1)
 def emit(label,d):
  z=np.bincount(idx//32,weights=d);ci=np.percentile(z[i].sum(1)/den,[2.5,97.5]);rows.append([k,name,label,d.mean(),*ci,int((z>0).sum()),len(w)])
  if not label.startswith('move'):print(k,name,label,np.round(rows[-1][3:6],4))
 for j,name in enumerate(['N49-N50','F49-N49']):
  for label,z in [('correct',pos),('wrong',neg),('wrong_adj',neg-null),('inversions',inv),('recurrent',both),('ap',-100*loss),('repeated',-100*co),('isolated',-100*(loss-co)),('specific',-100*(co-alt)),('all3',-100*all3),('onlyone',-100*one)]:emit(label,z[:,j+1]-z[:,j])
  for n in range(16):emit('move%d%d'%divmod(n,4),100*tr[:,j,n])
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
