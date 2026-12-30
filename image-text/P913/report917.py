import numpy as np,csv,hashlib
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','anchor','group','prefix','score','q','n_classes','triples','mean','lo','hi','classes_above_half']]
for k,n in enumerate([25,21]):
 a=np.load(f'p917{k}.npz');b=np.load(f'p915{k}.npz');assert str(a['code'])==sha('p917.py') and str(a['src'])==sha(f'p914{k}.npz');i=b['idx'];y=b['y'];rank=np.load(f'../P376/{k}.npz')['ranks'][i].min(1);hard=np.load(f'../P865/p865b{k}.npz')['ap'][i].max(1)<.5;idx=np.random.default_rng(42).integers(n,size=(10000,n))
 assert str(a['photo'])==sha(f'../P899/p899{k}.npz') and a['err'].max()<1e-5
 print(k,sha(f'p917{k}.npz'))
 for j in range(4):
  for g,mask in [('all',y>=0),('below32',rank>32),('hard',hard),('in32',(rank>0)&(rank<=32)),('missing',rank==0)]:
   ok=mask&(a['n'][:,j]>0);w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);keep=den>0
   if not ok.any():continue
   v=a['W'][ok,j];assert np.isfinite(v).all() and np.all(v[:,[2,3][j//2]]==.5)
   for l,name in enumerate('visual logit postCos P376 softPhoto softSketch DD norm lognorm_gap mismatch'.split()):
    z=v[:,l];u=np.bincount(y[ok],weights=z,minlength=n);row=[k+1,['postCos','P376'][j//2],g,['all','200'][j%2],name,ok.sum(),sum(w>0),a['n'][ok,j].sum(),z.mean(),*np.percentile(u[idx].sum(1)[keep]/den[keep],[2.5,97.5]),sum(u>.5*w)];rows.append(row)
    if g in ('all','below32','hard') and l in (3,7) and j==0:print(*row[:8],*np.round(row[8:11],5))
with open('matches917.csv','w',newline='')as f:csv.writer(f).writerows(rows)
rad=[['ext','group','metric','n','mean','lo','hi']]
for k,n in enumerate([25,21]):
 b=np.load(f'p915{k}.npz');y=b['y'];i=b['idx'];r=np.load(f'../P376/{k}.npz')['ranks'][i].min(1);idx=np.random.default_rng(42).integers(n,size=(10000,n));z=100*(b['D'][:,:,3]-b['D'][:,:,2]);
 for group,m in [('all',y>=0),('below32',r>32),('top32',(r>0)&(r<=32)),('missing',r==0)]:
  den=np.bincount(y[m],minlength=n)[idx].sum(1);q=den>0
  for j,key in enumerate(['ap','p200','top1','auc']):
   v=z[m,j];u=np.bincount(y[m],weights=v,minlength=n);row=[k+1,group,key,len(v),v.mean(),*np.percentile(u[idx].sum(1)[q]/den[q],[2.5,97.5])];rad.append(row)
   if j in [0,3]:print(*row[:4],*np.round(row[4:],4))
with open('norm917.csv','w',newline='')as f:csv.writer(f).writerows(rad)
