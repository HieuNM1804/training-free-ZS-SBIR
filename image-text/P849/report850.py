from pathlib import Path
import hashlib,numpy as np,csv
rows=[['split','subset','cut','n','ref','arc','gain','lo','hi','wins','enter','exit','repaired','broken']]
for k in range(2):
 f=np.load(f'p850{k}.npz');q=np.load(f'p849{k}.npz');r=np.load(f'../P376/{k}.npz');assert f['code'].item()==hashlib.sha256(Path('p850.py').read_bytes()).hexdigest();assert all(np.array_equal(f[j],q[j])for j in ['ap','ids','src','y','detail','checks','p','proof'])
 ids=f['ids'].ravel();y=r['y'][ids];rank=r['ranks'][ids,2];a,b=[100*f[j].astype(float) for j in (['cross','ap'] if k else ['ap','cross'])];boot=np.random.default_rng(42).integers(max(y)+1,size=(10000,max(y)+1));g=f['detail'][:,2]
 for group,m in [('all',rank>=0),('hit',(rank>0)&(rank<=32)),('miss',rank>32),('no_name',rank==0),('has_name',rank>0)]:
  assert np.array_equal(rank==0,r['w'][ids]<0);counts=np.bincount(y,weights=m);v=counts[boot].sum(1)
  for cut,z in [('all',a),('200',b),('200-all',b-a)]:
   d=z[:,2]-z[:,1];u=np.bincount(y,weights=m*d);ci=np.percentile(u[boot].sum(1)[v>0]/v[v>0],[2.5,97.5]);c=g[m].sum(0);row=[k+1,group,cut,m.sum(),z[m,1].mean(),z[m,2].mean(),d[m].mean(),*ci,(u>0).sum(),*c[[2,3,0,1]]];print(*row[:4],np.round(row[4:9],3),*row[9:12]);rows.append(row)
with open('cut850.csv','w',newline='') as t:csv.writer(t).writerows(rows)
