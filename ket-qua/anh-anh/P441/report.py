from audit import *
from collections import defaultdict
p=A.parent;rows=[['ext','control','metric','n','value','low','high','wins','C','positive','negative']];checks=[]
for k in range(2):
 z=np.load(A/f'{k}.npz');src=np.load(p/f'P291/source{k}.npz');b=np.load(p/f'P376/{k}.npz');h=np.load(p/f'P431/{k}.npz');y=b['y'];u=src['src'];v,r,e,n=z['a'].astype(float).T
 assert np.all(e>0) and np.array_equal(n,h['a'][:,:49].sum(1)) and np.array_equal(y,src['y'])
 assert z['qsha']==h['qsha'] and z['model']==h['model'] and int(z['rank'])==768 and max(z['orth'],z['err'])<1e-9
 V=v/e;R=r/e;ap=b['scores'][:,k,0].astype(float)*100
 assert np.all((V>=0)&(V<=1)&(R>=0)&(R<=1));d=dict(ext=k+1,n=len(y),learned=np.quantile(V,[.05,.5,.95]).tolist(),permuted=np.quantile(R,[.05,.5,.95]).tolist(),err=float(z['err']),orth=float(z['orth']));checks.append(d);print(d)
 for tag,block in [('src',n*0),('src_n',n)]:
  groups=defaultdict(list);store=defaultdict(list)
  for i in range(len(y)):groups[u[i],block[i]].append(i)
  for (source,_),ix in groups.items():
   if min(np.ptp(V[ix]),np.ptp(R[ix]))<=0:continue
   assert np.unique(y[ix]).size==1
   def delta(a,x):
    s=a[ix];t=x[ix];return t[s==s.max()].mean()-t[s==s.min()].mean()
   store[source].append([y[ix[0]],delta(V,ap),delta(R,ap),delta(V,ap)-delta(R,ap),delta(V,V),delta(V,R),delta(V,V)-delta(V,R)])
  data=np.array([np.mean(t,0) for t in store.values()]);
  for j,label in enumerate(['AP','sham','AP_minus_sham','R','R_sham_matched','R_diff'],1):
   row=[k+1,tag,label,len(data),*ci(data[:,j],data[:,0])];rows.append(row);print(*row[:4],np.round(row[4:7],5))
table(A/'geometry.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
