from data236 import read,words,R,np,csv
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent;rr=np.load(p/'wordrank.npy');rows=[];wd=words()
for k in range(2):
 _,y,x,h,v,ids,t=read(k);a=np.load(R/str(k)/'dominance.npz')['a'];r=rr[:len(a)];rr=rr[len(a):];assert np.array_equal((a[:,15]==a[:,16]),(r==0).all(1));ok=a[:,3]==1;ap=x[:,6,0 if not k else 2]*100
 for role,m in [('right',ok),('wrong',~ok),('wrong tail',(~ok)&(a[:,15]!=ids[:,0,0]))]:
  m&=r[:,0]>0 if role!='right' else True
  for j,ctx in enumerate(['D','Dcenter','P','Pcenter','either']):
   z=(r[:,2*j:2*j+2] if j<4 else r).min(1)
   for t in [1,10,100]:
    c=m&(z<=t);rows.append([k+1,role,ctx,t,sum(m),sum(c),c.sum()/m.sum(),((100-ap)*c).mean()]);
    if ctx=='either' and 'wrong' in role:print(k+1,role,t,np.round(rows[-1][4:],3))
  if role=='wrong':
   for mask in [m&(z<=10),m&(z>100)]:print(Counter((wd[i],wd[j]) for i,j in a[mask,15:17].astype(int)).most_common(5))
with (p/'locality.csv').open('w',newline='') as f:csv.writer(f).writerows([['split','role','ctx','top','all','near','frac','loss'],*rows])
