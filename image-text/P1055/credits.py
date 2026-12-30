"""Additive precision credits from stored top-200 rankings only."""
import numpy as np,zipfile,io,csv
from pathlib import Path
rows=[]
for i,n in [(1,300),(2,252)]:
 z=zipfile.ZipFile(f'ph1055b-{i}.zip');a=np.load(io.BytesIO(z.read(f'split{i}/{n:05}.npz')))
 v=np.load(Path(f'../../visual-2/V125/pilot1/split{i}/{n:05}.npz'))
 assert np.array_equal(v['index'],a['index'])
 R=v['source'][:,17,12:13];h=a['hits'].astype(float);count=h.sum(2)
 raw=h*h.cumsum(2)/np.arange(1,201);cols=[17]+list(range(25,33));m=a['metrics'][:,cols,:].astype(float)*100
 assert np.max(abs(raw.sum(2)*100/count.clip(1)-m[:,:,2]))<2e-5
 assert np.max(abs(count*.5-m[:,:,3]))<1e-5
 for metric,denom,j in [('AP200',count.clip(1),2),('APall',R,0)]:
  credit=100*raw/denom[:,:,None];one=credit*(h.cumsum(2)==1)
  parts=[one.sum(2),(credit-one).sum(2),credit[:,:,:20].sum(2),credit[:,:,20:100].sum(2),credit[:,:,100:].sum(2),m[:,:,j]-credit.sum(2)]
  for k,ref in [(0,1),(2,1),(2,3),(5,1)]:
   delta=lambda x:x[:,ref]-x[:,k]
   x=delta(m[:,:,j]); vals=[delta(p).mean() for p in parts]
   assert abs(sum(vals[2:])-x.mean())<1e-6
   rows.append([i,metric,a['modes'][cols[ref]],a['modes'][cols[k]],x.mean(),*vals,int(sum(x>0)),int(sum(x<0)),*np.quantile(x,[.1,.5,.9])])
with open('credits.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split metric method reference delta first_in200 further_in200 rank1_20 rank21_100 rank101_200 remainder wins losses p10 p50 p90'.split());w.writerows(rows)
