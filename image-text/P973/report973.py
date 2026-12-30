import numpy as np, json,csv,hashlib
from pathlib import Path as P
rows=[['ext','group','criterion','weight','n','count','pct','low','high']]
for k in range(2):
 def read(d,n):
  p=P(f'../P{d}');f=p/f'p{n}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 z=read(972,972);a=read(947,'948c');b=read(961,961);r=np.load(f'../P376/{k}.npz');y=z['y'];ix=z['idx'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(z[i],v[i])for v in (a,b)for i in ['idx','y']) and np.array_equal(y,r['y'][ix]);name=r['w'][ix].astype(int);w=a['W'].astype(int);g=b['groups'];print('words',name.min(),name.max(),g.shape);over=a['single'].min(0)>=.5;exact=w==name[:,None];related=(g[w]==g[name.clip(0,len(g)-1),None])&(name[:,None]>=0)&(name[:,None]<len(g));assert (exact<=related).all();masks=np.stack([(over&f).any(1)for f in [np.ones_like(exact),~exact,~related,exact]],axis=1);lost=100-z['best'];hard=z['best']<50
 np.savez_compressed(f'p973{k}.npz',idx=ix,y=y,hard=hard,loss=lost,masks=masks)
 for title,q in [('hard',hard),('rescued',z['hard']&~hard),('base_ok',~z['hard'])]:
  for test,h in zip(['any','ex_name','ex_group','only_name'],masks.T):
   for label,weight in [('queries',q*1.),('loss',q*lost)]:
    B=lambda v:np.bincount(y,v,minlength=C);s=B(weight*h)*100;n=B(weight);u=s[sel].sum(1);t=n[sel].sum(1);row=[k+1,title,test,label,q.sum(),(q&h).sum(),s.sum()/n.sum(),*np.percentile(u[t>0]/t[t>0],[2.5,97.5])];rows.append(row)
    if title=='hard' or test=='any':print(*row[:6],np.round(row[6:],3))
with open('effects973.csv','w',newline='')as f:csv.writer(f).writerows(rows)
