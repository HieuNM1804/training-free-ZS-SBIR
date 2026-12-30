import numpy as np, csv, hashlib
from pathlib import Path
rows=[]
for i in (1,2):
 f=Path(f'../P539/terms{i-1}.npz');a=np.load(f);Y=a['y'];w=a['ratios'].astype(float);n=len(Y);C=len(set(Y));print(i,hashlib.sha256(f.read_bytes()).hexdigest())
 v=100*a['scores'][:,i-1].astype(float);g=v[:,1:]-v[:,0,None];best=g.max(1);av=g.mean(1);kl=g[np.arange(n),a['choice'][:,0]]
 b=np.random.default_rng(42).multinomial(C,np.full(C,1/C),10000)
 assert (np.bincount(Y)==40).all() and np.isfinite(w).all()
 def emit(name,x):
  t=np.bincount(Y,weights=x)/40;lo,hi=np.quantile(b@t/C,[.025,.975]);rows.append([i,name,x.mean(),lo,hi]);print(name,*(round(r,3) for r in rows[-1][2:]))
 for cut in [0,1,5]:
  counts=(g>cut).sum(1);print('cut',cut,'median',np.median(counts),'none',sum(counts==0));emit(f'count_above_{cut}',counts)
 emit('DD',v[:,0]);emit('kl_or_keep_oracle',v[:,0]+np.maximum(0,kl));emit('uniform_or_keep_oracle',v[:,0]+np.maximum(0,av))
 for name,s in [('low_DD',-w[:,0]),('route_dispersion',w[:,1:].std(1)),('max_route_confidence',w[:,1:].max(1))]:
  for tag,t in [('any_5',best>5),('average_0',av>0),('P538_0',kl>0)]:
   delta=s[:,None]-s[None,:];mask=t[:,None]&(~t[None,:])&(Y[:,None]==Y[None,:]);den=mask.sum(1);hit=(((np.sign(delta)+1)/2)*mask).sum(1)
   H=b@np.bincount(Y,weights=hit);D=b@np.bincount(Y,weights=den);lo,hi=np.quantile(100*H[D>0]/D[D>0],[.025,.975]);rows.append([i,name+'_'+tag,100*hit.sum()/den.sum(),lo,hi]);print(rows[-1][1],*(round(r,2) for r in rows[-1][2:]))
with open('summary.csv','w',newline='') as h:
 z=csv.writer(h);z.writerow(['split','metric','mean','low','high']);z.writerows(rows)
