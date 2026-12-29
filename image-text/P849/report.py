from pathlib import Path
import hashlib,csv,numpy as np
names=['DD','P376','arc','reverse','tangent','shift','preserve']
rows=[['split','subset','method','baseline','n','map','base','delta','lo','hi','pos','corrected','broken','enter','exit']]
for k in (0,1):
 f=np.load(f'p849{k}.npz');prior=np.load(f'../P808/p813{k}.npz');r=np.load(f'../P376/{k}.npz');ix=f['ids'].ravel();y=f['y'].repeat(2);a=100*f['ap'].astype(float);detail=f['detail'];assert f['code'].item()==hashlib.sha256(Path('p849.py').read_bytes()).hexdigest()
 assert np.array_equal(ix,prior['ids'].ravel()) and np.array_equal(y,r['y'][ix]) and np.array_equal(f['ap'][:,:2],prior['ap'][:,:2]);assert np.array_equal(f['checks'][:,:64],prior['checks'][:,:64]);print('check',f['checks'][:,-2:].max(),a.mean(0),f['proof'])
 boot=np.random.default_rng(42).integers(max(y)+1,size=(10000,max(y)+1));print('details',detail.shape)
 for subset,m in [('all',np.ones(len(ix),bool)),('miss',r['ranks'][ix,2]>32),('hit',(r['ranks'][ix,2]>0)&(r['ranks'][ix,2]<=32))]:
  for i,j in ([(2,1),(2,0),(2,3),(2,5),(3,1),(4,1),(5,1),(6,1)] if subset=='all' else [(2,1)]):
   d=a[:,i]-a[:,j];g=np.bincount(y,weights=m*d);n=np.bincount(y,weights=m);z=n[boot].sum(1);ci=np.percentile(g[boot].sum(1)[z>0]/z[z>0],[2.5,97.5]);row=[k+1,subset,names[i],names[j],m.sum(),a[m,i].mean(),a[m,j].mean(),d[m].mean(),*ci,(g>0).sum(),*(detail[m,i].sum(0) if j==1 else ['']*4)];rows.append(row);print(*row[:5],np.round(row[5:11],4),*row[11:])
with open('results.csv','w',newline='') as g:csv.writer(g).writerows(rows)
