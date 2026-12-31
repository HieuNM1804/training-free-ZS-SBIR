import csv, numpy as np, hashlib, json
from pathlib import Path as P
rows=[]
for j in '12':
 def get(t):
  p=P(f'{t}_{j}_ap.npz');assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(P(t+'.audit.json').read_text())[j];return np.load(p,allow_pickle=False)
 g=get('geometry'); c=get('check');m=get('matched');assert all(z['rgb']==g['rgb'] and np.array_equal(z['y'],g['y']) for z in (c,m));ls,ix=np.unique(c['y'],return_inverse=True);k=len(ls);w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
 for key,x in zip(g['names'],g['ap'].T):
  if key=='edge' and (x>0).mean()<.25:print(j,'nonzero edge',sum(x>0));continue
  masks=[]
  for r in [0,3]:
   mask=np.zeros(len(ix),bool)
   for t in range(k):
    ids=np.flatnonzero(ix==t);sub=np.array_split(ids[np.argsort(x[ids],kind='stable')],4)[r];mask[sub]=True
   masks.append(mask)
  for name,dd in [('post',c['ap'][:,4]-c['ap'][:,2]),('mid',m['ap'][:,4]-m['ap'][:,2]),('post_sham',c['ap'][:,4]-c['ap'][:,5]),('mid_sham',m['ap'][:,4]-m['ap'][:,5])]:
   def boot(s):return w@np.bincount(ix[s],weights=dd[s])/(w@np.bincount(ix[s]))
   lo,hi=masks;l,u=np.quantile(boot(hi)-boot(lo),[.025,.975]);r=[j,key,name,sum(lo),sum(hi),x[lo].mean(),x[hi].mean(),dd[lo].mean(),dd[hi].mean(),dd[hi].mean()-dd[lo].mean(),l,u];rows.append(r)
   if key in ('border','offset','edge') and name in ('post','mid'):print(j,key,name,np.round(r[5:],4))
with open('geometry_compare.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('split factor treatment low_n high_n low_mean high_mean low_delta high_delta diff lo hi'.split());w.writerows(rows)
