from pathlib import Path as P
import numpy as np, hashlib,json,csv
r=P(__file__).resolve().parent
rows=[]
for j in '12':
 def get(t):
  p=r/f'{t}_{j}_ap.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((r/(t+'.audit.json')).read_text())[j];return np.load(p,allow_pickle=False)
 g=get('geometry');c=get('check');m=get('matched');assert all(z['rgb']==g['rgb'] and np.array_equal(z['y'],g['y']) for z in (c,m));ls,ix=np.unique(c['y'],return_inverse=True);k=len(ls);W=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
 edge=g['ap'][:,list(g['names']).index('edge')];touch=edge>0
 N=np.bincount(ix);T=np.bincount(ix[touch],minlength=k);assert min(T)>0 and min(N-T)>0
 def cmp(d):
  a=np.bincount(ix[touch],weights=d[touch])/T;b=np.bincount(ix[~touch],weights=d[~touch])/(N-T);err=a-b
  ci=np.quantile(W@(T*err)/(W@T),[.025,.975]);return [np.average(a,weights=T),np.average(b,weights=T),np.average(err,weights=T),*ci,int((err>0).sum())]
 for tag,data in [('post',c),('mid',m)]:
  byname=dict(zip(data['names'],data['ap'].T.astype(float)))
  for target in ['photo','shuffled','uniform']:
   v=cmp(byname['both']-byname[target]);rows.append([j,tag,target,sum(touch),k,*v]);print(j,tag,target,np.round(v,3))
with (r/'edge_compare.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split family control touch_n classes touch_delta other_delta difference low high positive'.split());w.writerows(rows)
