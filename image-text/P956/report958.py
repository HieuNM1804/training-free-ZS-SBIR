import numpy as np,hashlib,csv,json
from pathlib import Path as P
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','route','move','m','base','gain','ci_lo','ci_hi','total']]
for k in (0,1):
 z=np.load(f'p958{k}.npz');a=np.load(f'p957{k}.npz');assert z['code']==sha('p958.py') and z['ref']==sha(f'p957{k}.npz') and z['digest']==a['digest'] and all(np.array_equal(z[i],a[i])for i in ('idx','y'))
 y=z['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));print('cost',z['elapsed'])
 for h,name in enumerate(['P376','DD']):
  R=z['r'][:,h].astype(float);J=np.arange(1,R.shape[1]+1);ok=R>0;n=ok.sum(1);assert (ok==(J<=n[:,None])).all();R[~ok]=np.inf;assert np.all(R>=J)
  base=100*(J/R).sum(1)/n;assert max(abs(base-100*a['out'][:,0,h,0]))<.00005
  for key in ['positive','negative']:
   for m in range(1,1001):
    if key=='positive':v=100*(np.minimum(n,m)+(((J+m)/(R+m))*(J+m<=n[:,None])).sum(1))/n
    else:v=100*(J/np.maximum(R-m,J)).sum(1)/n
    if key=='positive' and m==5:assert max(abs(v-z['verify'][:,h]*100))<.00005
    d=v-base;bs=np.bincount(y,d,minlength=C);ci=np.percentile(bs[sel].sum(1)/len(y),[2.5,97.5]);rows.append([k+1,name,key,m,base.mean(),d.mean(),*ci,v.mean()]);
    if m>=5 and d.mean()>=4 and v.mean()>=80:break
   for title,col,target in [('4',5,4),('80',8,80)]:
    sub=[row for row in rows[1:]if row[:3]==[k+1,name,key]and row[col]>=target];print(k+1,name,key,title, np.round(sub[0][3:],4) if sub else 'over 1000')
with open('effects958.csv','w',newline='')as f:csv.writer(f).writerows(rows)
