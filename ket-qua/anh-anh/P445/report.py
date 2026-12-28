from audit import *
from itertools import combinations
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rng=np.random.default_rng(42);test=0
for _ in range(40):
 q=rng.dirichlet(np.ones(7));P=rng.dirichlet(np.ones(7),11);T=P[:4];B=P[4:];M=(T@q).max();c=(B*q).cumsum(0)/np.arange(1,8)[:,None]
 for m in range(1,6):
  lower=(np.sort(c,axis=1)[:,:7-m].sum(1)-M).max()
  for sel in combinations(range(7),m):
   for scale in (0.,rng.random()):
    x=q.copy();x[list(sel)]*=scale
    assert (B@x).max()-(T@x).max()>=lower-1e-12;test+=1
print('test',test)
rows=[['split','witness','min_edits','cases','n','pct','lo','hi','wins','C','plus','minus','loss_points','P444_overlap']]
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P442/{k}.npz');r=np.load(A.parent/f'P444/{k}.npz');i=z['sel'];y=z['y'][i];g=z['delta'];cnt=np.diff(b['ptr']);M=z['M'];repaired=(r['above'][i,1:3]==0).any(1)
 assert all(str(b[t])==str(z[t]) for t in ('qsha','psha','gridsha','gallery')) and np.array_equal(np.flatnonzero(cnt),i) and np.array_equal(z['y'],b['y']) and np.array_equal(b['y'],r['y'])
 assert np.isfinite(g).all() and np.all(g[:,1]>=g[:,0]-1e-13) and (np.diff(g,axis=-1)<=1e-13).all() and (z['witness']<=cnt[i,None]).all()
 print('P444 max',g[repaired,1,0].max(),'M min',M.min())
 for t,lab in enumerate(['first','prefix']):
  for j in (0,1,3,7):
   sel=g[:,t,j]>1e-12;row=[k+1,lab,j+2,int(sel.sum()),len(i),*ci(100.*sel,y),float((100.-100*b['ap'][i,0].astype(float))[sel].sum()/len(z['y'])),int(sum(sel&repaired))];rows.append(row);print(row[:5],np.round(row[5:8],4),row[-2:])
table(A/'bounds.csv',rows)
