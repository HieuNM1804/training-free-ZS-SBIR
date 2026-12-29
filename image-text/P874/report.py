import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
R=[['ext','domain','stage','same','permuted','diff','lo','hi','negative','within_class','crossclass']];H=[['ext','domain','stage','head','same','permuted','negative']]
for k in [0,1]:
 a=np.load(f'p874{k}.npz');assert sha('p874.py')==str(a['code']);b=np.load(f'../P873/p873{k}.npz');assert np.array_equal(a['idx'],b['idx'])
 for q in 'pq':
  w=a[q+'size'];n=sum(w);K=len(w);assert n==([17100,12552] if q=='p' else [1000,840])[k];g=np.random.default_rng(42);W=np.eye(K)[g.integers(K,size=(10000,K))].sum(1);den=W@w
  for j,t in enumerate(['value','out','text']):
   p=q+str(j);d=a[p+'w'];m=a[p+'cross'];neg=a[p+'n'].sum(0)/n;x=d.sum(0)/n;z=(m.sum((0,1))-x*n)/(n*(n-1));u=W@d.mean(1);v=((W@m.mean(2))*W).sum(1);ci=np.percentile(u/den-(v-u)/(den*(den-1)),[2.5,97.5]);within=(np.trace(m.mean(2))-d.mean(1).sum())/(w@(w-1));between=(m.mean(2).sum()-np.trace(m.mean(2)))/(n*n-w@w);r=[k+1,q,t,x.mean(),z.mean(),(x-z).mean(),*ci,neg.mean(),within,between];print(k+1,q,t,np.round(r[3:],4));R.append(r);H.extend([[k+1,q,t,h,x[h],z[h],neg[h]]for h in range(12)])
   if t=='text' and q=='q':assert abs(neg.mean()-(b['params'][:,1]==0).mean())<1e-4
for f,v in [('effects',R),('head',H)]:
 with open(f+'.csv','w',newline='') as h:csv.writer(h).writerows(v)
P('manifest.json').write_text(json.dumps({x.name:sha(x)for x in P().iterdir()if x.suffix in {'.md','.py','.csv','.npz'}},indent=2))
