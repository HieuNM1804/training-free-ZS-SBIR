import numpy as np,hashlib,csv,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','route','metric','pct','lo','hi']]
for k in range(2):
 a=np.load(f'p1000{k}.npz');b=np.load(f'../P998/p998{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p1000.py')and a['ref']==sha(f'../P998/p998{k}.npz')and max(a['err'])<1e-5 and all(np.array_equal(a[m],b[m])for m in ('idx','y'))
 print(k+1,'elapsed',a['elapsed'],'peak',a['peak'],'err',max(a['err']))
 for j,name in enumerate(['V','P376']):
  ap,H,n,m,d,f,L,K,h,g,u,t,p=a['stats'][:,j].T;assert np.array_equal(b['n'],m) and (H==0).sum()==(ap==0).sum();assert np.all((m<=n)&(g<=h+1e-10)&(K<=L+1e-10)&(g>=u-1e-10));assert (a['ranks'][:,j]<=(200 if k else 17100)).sum()==f.sum()
  B=lambda v:np.bincount(y,v,minlength=C);ones=np.ones_like(H)
  def prop(x,y=ones):
   b=B(x);c=B(y);return np.r_[b.sum()/c.sum(),b[sel].sum(1)/c[sel].sum(1)]*100
  def emit(key,v):
   row=[k+1,name,key,v[0],*np.percentile(v[1:],[2.5,97.5])];rows.append(row);print(name,key,np.round(row[-3:],4))
  for key,v in [('ap',prop(ap)),('zero',prop(H==0)),('queries',prop(m>0)),('sample',prop(n,p)),('matched',prop(m,n)),('hits',prop(f,d)),('loss',prop(K,L)),('harm',prop(g,h)),('actual',prop(u,h)),('gap',prop(g,h)-prop(m,n)),('tie',prop(t,L)),('harm_AP_HT',prop(h*p/n)),('loss_AP_HT',prop(L*p/n))]:emit(key,v)
with open('effects1000.csv','w',newline='')as f:csv.writer(f).writerows(rows)
