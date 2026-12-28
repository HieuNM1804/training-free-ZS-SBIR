from pathlib import Path
import sys,csv,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'P241'))
from audit import read,ci
rows=[['ext','group','n','effect','estimate','lo','hi','pos','classes','gross_plus','gross_minus']]
for k,n in enumerate((14179,12694)):
 m,y,v=read(D.parent/'P241/pair241a'/str(k))
 a,b,c,d=v[:,1:5,0].T
 assert len(y)==n and m['beta']==90
 z=np.load(D.parent/f'P376/{k}.npz');assert np.array_equal(z['y'],y)
 meta=json.loads((D.parent/f'P376/encoded{k}.json').read_text());assert all(m[t]==meta[t] for t in ['qsha','nq','model','beta']) and all(m[t]==str(z[t]) for t in ['psha','gallery'])
 ref=z['scores'][:,k,0].astype(float)*100;deep=z['ranks'][:,0]>512
 assert len(y)==len(ref) and deep.sum()==[1929,2369][k]
 best=np.maximum.reduce([a,b,c,d]);ddbest=np.maximum(best,ref)
 for name,x in [('native',a),('sketch',b),('photo',c),('both',d),('DD_reference',ref),('sketch_gain',b-a),('photo_gain',c-a),('photo_gain_after_sketch',d-b),('sketch_gain_after_photo',d-c),('interaction',(d-b)-(c-a)),('oracle4',best),('oracle4_or_DD',ddbest),('stronger_photo_oracle_given_route_sketch',np.maximum(d,b)),('oracle4_or_DD_minus_DD',ddbest-ref)]:
  for g,mask in [('all',np.ones(n,bool)),('deep_DD',deep),('remaining',~deep)]:
   stat=ci(x[mask],y[mask]);rows.append([k+1,g,int(mask.sum()),name,*stat]);
   if g=='all':print(k+1,name,np.round(stat[:3],3))
with (D/'audit.csv').open('w',newline='')as f:csv.writer(f).writerows(rows)
