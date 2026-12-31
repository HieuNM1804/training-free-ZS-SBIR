"""Post-hoc only. No label is available to an encoder or a ranker."""
from pathlib import Path as P
import numpy as np, csv,json,hashlib
r=P(__file__).resolve().parent
rows=[]
for j in '12':
 def verified(tag):
  f=r/f'{tag}_{j}_ap.npz';d=json.loads((r/(tag+'.audit.json')).read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==d[j]
  x=np.load(f,allow_pickle=False);return x,dict(zip(x['names'],x['ap'].astype(float).T))
 a,x=verified('check');b,y=verified('matched');assert np.array_equal(a['y'],b['y']) and a['rgb']==b['rgb']
 for l,h in [('both','rim_11'),('mid_both','both')]:assert abs(x[l]-y[h]).mean()<.001
 base=x['FP'].mean();target=base+5
 for label,stack in [('depth',[x['both'],y['both']]),('depth+omit',[x['both'],y['both'],x['photo'],y['photo']]),('reference',[x['both'],y['both'],x['photo'],y['photo'],x['uniform'],y['uniform'],x['distance'],y['distance'],y['mid10'],y['mid11']])]:
  mat=np.stack(stack);fixed=mat.mean(1).max();oracle=mat.max(0).mean();share=(target-fixed)/(oracle-fixed)
  row=[j,label,len(mat),len(a['y']),base,fixed,oracle,target,oracle-target,share];rows.append(row);print(j,label,np.round(row[4:],4))
with (r/'depth_oracle.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split family choices queries FP fixed oracle goal gap required_fraction'.split());w.writerows(rows)
