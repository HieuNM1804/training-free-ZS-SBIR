from pathlib import Path as P
import hashlib,numpy as np,csv
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','set','head','weight','metric','n','mean','lo','hi']]
for k in (0,1):
 a=np.load(f'p976{k}.npz');b=np.load(f'../P974/p974c{k}.npz');h=np.load(f'../P973/p973{k}.npz');y=a['y'];C=len(set(y));ix=np.arange(len(y));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 assert a['code']==sha('p976.py') and a['ref']==sha(f'../P974/p974c{k}.npz') and all(np.array_equal(a[i],v[i]) for v in (h,b)for i in ('idx','y')) and np.array_equal(b['counts'],a['counts']) and max(a['err'])<1e-10
 print(k,a['elapsed'],a['peak'],max(a['err']),a['ties'].sum())
 for label,q in [('hard',h['hard']),('other',~h['hard']),('all',ix>=0)]:
  n=np.bincount(y[q],minlength=C);den=n[sel].sum(1)
  for j,name in enumerate(['DD','P376']):
   for weight,div in [('raw',1.),('adjusted',a['counts'])]:
    M=a['mass'][:,j]/div;S=M.sum(1);o=S[ix,y];w=S.copy();w[ix,y]=-np.inf;other=(S.sum(1)-o)/(C-1);test={'pair':((np.sign(o[:,None]-S).sum(1)/(C-1))+1)*.5,'best':.5+.5*np.sign(o-w.max(1)),'mean':.5+.5*np.sign(o-other),'mass':o,'r1_32':M[ix,0,y],'r33_512':M[ix,1,y],'r513':M[ix,2,y]}
    for key,d in test.items():
     v=np.bincount(y[q],100*d[q],minlength=C);num=v[sel].sum(1);row=[k+1,label,name,weight,key,q.sum(),v.sum()/q.sum(),*np.percentile(num[den>0]/den[den>0],[2.5,97.5])];rows.append(row)
     if (label=='hard' and (weight=='raw' or key in ('pair','best','mean'))) or label=='other' and key=='best' and weight=='adjusted': print(label,name,weight,key,np.round(row[6:],4))
with open('effects976.csv','w',newline='')as f:csv.writer(f).writerows(rows)
