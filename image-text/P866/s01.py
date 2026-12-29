import csv,numpy as np
from pathlib import Path
out=[['ext','contrast','term','effect','lo','hi','positive','C','loo_min','loo_max']]
for k in (1,2):
 def get(p):return [r for r in csv.DictReader(open(f'../P{p}/class_ap.csv'))if int(r['split'])==k]
 keys=lambda a:[(r['class'],r['n'],r['0'])for r in a];a=get(241);w=np.array([int(r['n'])for r in a]);assert sum(w)==[14179,12694][k-1];sel=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[sel].sum(1)
 def stats(n,t,x):
  m=x*w;ci=np.percentile(m[sel].sum(1)/den,[2.5,97.5]);z=(m.sum()-m)/(sum(w)-w);out.append([k,n,t,m.sum()/sum(w),*ci,(x>0).sum(),len(w),z.min(),z.max()]);
  if n=='32875-601':print(k,t,np.round(out[-1][3:8],3))
 d={}
 for p,n in [(253,601),(243,20931),(241,32875)]:
  a0=get(p);assert keys(a)==keys(a0);d[n]=np.array([[float(r[str(i)])for r in a0]for i in range(1,5)])
 for i,j in [(32875,601),(20931,601),(32875,20931),(32875,0),(20931,0),(601,0)]:
  u,s,p,b=d[i]-d.get(j,0);n=f'{i}-{j}'
  for name,e in [('joint',b-u),('s_native',s-u),('p_native',p-u),('s_fixed',b-p),('p_fixed',b-s),('s_average',(s-u+b-p)/2),('p_average',(p-u+b-s)/2),('cross',b-p-s+u),('s_minus_p',s-p)]:stats(n,name,e)
with open('matched.csv','w',newline='')as f:csv.writer(f).writerows(out)
