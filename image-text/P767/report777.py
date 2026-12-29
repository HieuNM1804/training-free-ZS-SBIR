from pathlib import Path
import csv,numpy as np,hashlib
rows=[['split','mode','n','floor','cos_hit','other_drawing_hit','cos_only_floor','mean','lo','hi','delta','dlo','dhi']]
for k in (0,1):
 f=np.load(f'p774{k}.npz');assert f['code']==hashlib.sha256(Path('p774.py').read_bytes()).hexdigest();n=len(np.unique(f['y']));assert np.array_equal(f['y'],np.arange(n).repeat(20)) and len(np.unique(f['src']))==20*n
 src=f['ap'].astype(float)*100;x=src[:,1];c=src[:,3];m=x==0;assert np.array_equal(m,f['p'][:,1]==0) if k else not m.any();other=x.reshape(-1,2)[:,::-1].ravel();ix=np.random.default_rng(42).integers(n,size=(10000,n))
 for name,o in [('P376',x),('cos_at_zero',np.where(m,c,x)),('sibling_at_zero',np.where(m,other,x)),('perfect_at_zero',np.where(m,100.,x)),('better_of_two',np.maximum(x,c))]:
  row=[k+1,name,len(x),m.sum(),sum(m&(c>0)),sum(m&(other>0)),sum((~m)&(c==0))]
  for a in (o,o-x):
   b=a.reshape(n,40).mean(1);row.extend([a.mean(),*np.percentile(b[ix].mean(1),[2.5,97.5])])
  rows.append(row);print(row[:2],list(map(int,row[2:7])),np.round(row[7:],4))
with open('results777.csv','w',newline='')as file:csv.writer(file).writerows(rows)
