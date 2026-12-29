import numpy as np,hashlib,csv
from pathlib import Path
rng=np.random.default_rng(42)
def ci(v,g):
 i=np.unique(g,return_inverse=True)[1];n=np.bincount(i);s=np.bincount(i,weights=v);b=rng.integers(len(n),size=(10000,len(n)));return np.percentile(s[b].sum(1)/n[b].sum(1),[2.5,97.5])
rows=[['split','set','name','contrast','n','clusters','base','new','delta','low','high','top1_before','top1_after','p200_delta']]
for k in range(2):
 z=np.load(f'p807{k}.npz');p=np.load(f'p806{k}.npz');f=np.load(f'../P720/fresh{k}.npz');i=z['idx'];g=z['grp'];a=z['ap']*100.;y=z['y'];cl=z['classes'].tolist();t=z['top'];h=z['hits'].astype(float)/2;I=z['words'];assert z['code']==hashlib.sha256(Path('p807.py').read_bytes()).hexdigest() and np.array_equal(y,f['y'][g]) and len(set(i))==len(i) and z['model']==p['model'];old=np.isin(i,p['idx']);assert np.array_equal(i[old],p['idx']);diff=abs(z['ap'][old,:7]-p['ap'][:,[0,-2,-1,12,13,32,24]]);print(k,len(g),diff.max(),diff.mean());assert diff.max()<.001
 for lab,sel in [('all',i>=0),('remaining',~old)]:
  def compare(w,b,c,title):
   m=sel if w=='mAP' else sel&(y==cl.index(w));clusters=(y if w=='mAP' else g)[m];d=a[m,c]-a[m,b];ii=I[{'harp':2,'dolphin':7,'skyscraper':5}.get(w,0)];r=[k+1,lab,w,title,m.sum(),len(np.unique(clusters)),a[m,b].mean(),a[m,c].mean(),d.mean(),*ci(d,clusters),*((t[m,j]==ii).sum() if w!='mAP' else ''for j in (b,c)),(h[m,c]-h[m,b]).mean()];rows.append(r);print(*r[:6],np.round(r[6:11],3),*r[11:13])
  compare('mAP',0,1,'joint');compare('mAP',0,2,'generic');compare('mAP',0,3,'harp_only');
  if k:compare('dolphin',0,5,'drawing');compare('skyscraper',0,6,'drawing')
  else:
   for b,title in [(0,'default'),(4,'generic'),(7,'comma'),(8,'old_photo')]:compare('harp',b,3,title)
with open('expanded.csv','w',newline='')as f:csv.writer(f).writerows(rows)
