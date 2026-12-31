from send import run,R
import json,sys,csv
source='''
from pathlib import Path
import numpy as np,json,hashlib
p=Path('/content/fp80_b32/patchstudy');output=[]
for j in '12':
 z=np.load(p/f'{tag}_{j}.npz');a=z['ap'].astype(float);y=z['y'];names=z['names'];n=len(y);e=z['extra'];fn=p/f'{tag}_{j}.npz';sha=hashlib.sha256(fn.read_bytes()).hexdigest();assert sha in (p/(tag+'.log')).read_text()
 _,g=np.unique(y,return_inverse=True);k=len(np.unique(y));w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=w@np.bincount(g)
 def ci(d):return [d.mean(),*np.quantile(w@np.bincount(g,weights=d)/den,[.025,.975])]
 if tag=='witness':
  cut=np.load(p/f'cut2_{j}.npz');assert np.array_equal(cut['ids'],z['ids']);ink=e[:,-49:];idx=cut['extra'][:,:6].astype(int);sel=ink[np.arange(n)[:,None],idx];print(j,'prediction-target minus foil',np.round(ci(e[:,0]),6),'empty <0.1%',(sel<.001).mean(0).round(3),'mean ink',sel.mean(0).round(3))
 for i,name in enumerate(names):
  b=a[:,i];d=b-a[:,0];output.append([j,str(name),n,b.mean(),*ci(d),z['pr'][:,i].mean().item(),int(sum(d>=10)),int(sum(d<=-10)),int(sum(np.bincount(g,weights=d)>0)),k,sha[:12]])
print('TABLE'+json.dumps(output))'''
for tag in sys.argv[1:]:
 txt=run('tag='+repr(tag)+'\n'+source,'Paired class comparison '+tag);a,b=txt.split('TABLE');print(a);rows=json.loads(b)
 with (R/(tag+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow('split method n mAP delta low high precision up10 down10 positive classes sha256'.split());w.writerows(rows)
 (R/(tag+'.diagnostic.txt')).write_text(a)
 for u,v in zip(rows[:len(rows)//2],rows[len(rows)//2:]):print(u[1],*[round(r[3],3) for r in (u,v)])

