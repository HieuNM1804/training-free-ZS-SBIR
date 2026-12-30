import numpy as np,csv,hashlib
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','anchor','cut','stratum','metric','q','classes','pairs','value','lo','hi']]
for k,n in enumerate([25,21]):
 a=np.load(f'p918{k}.npz');b=np.load(f'p915{k}.npz');r=np.load(f'p917{k}.npz');i=b['idx'];y=b['y'];rank=np.load(f'../P376/{k}.npz')['ranks'][i].min(1);idx=np.random.default_rng(42).integers(n,size=(10000,n));print('sha',k,sha(f'p918{k}.npz'))
 assert str(a['code'])==sha('p918.py') and str(a['src'])==sha(f'p917{k}.npz') and np.array_equal(a['n'],r['n']);assert np.allclose(a['W'][:,:,[0,4]],r['W'][:,:,[8,7]],equal_nan=True,atol=1e-10)
 for j in range(4):
  for group,m in [('all',y>=0),('below32',rank>32),('top32',(rank>0)&(rank<=32)),('missing',rank==0)]:
   ok=m&(a['n'][:,j]>0);w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);keep=den>0
   if not ok.any():continue
   V=a['W'][ok,j];assert np.isfinite(V).all() and abs(V[:,0]-V[:,1]-V[:,2]).max()<1e-10
   for key,v in zip('log class within null win winclass winwithin winnull diffLog diffWin'.split(),[*V.T,V[:,2]-V[:,3],V[:,6]-V[:,7]]):
    u=np.bincount(y[ok],weights=v,minlength=n);row=[k+1,['cos','dot'][j//2],['all','200'][j%2],group,key,ok.sum(),sum(w>0),a['n'][ok,j].sum(),v.mean(),*np.percentile(u[idx].sum(1)[keep]/den[keep],[2.5,97.5])];rows.append(row)
    if j==0 and group in ('all','below32'):print(*row[:6],*np.round(row[8:],5))
with open('parts918.csv','w',newline='')as f:csv.writer(f).writerows(rows)
