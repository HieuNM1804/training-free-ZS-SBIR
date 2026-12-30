from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','route','set','band','n','hits','q_pct','lo','hi','loss_pct','lo','hi']];byclass=[]
for k in range(2):
 a=np.load(f'p974c{k}.npz');z=np.load(f'../P973/p973{k}.npz');y=z['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));num=a['counts'];no=num[y]==0;mask=z['hard'];loss=z['loss'];rank=a['rank'];print('ext',k+1,'checks',[(s,a[s].item()) for s in ['changed','maxerr','threshold','olderr','elapsed','peak']],max(a['err']),'counts',num)
 assert a['code']==sha('p974c.py') and a['ref']==sha(f'../P947/p948c{k}.npz') and all(np.array_equal(a[i],z[i]) for i in ('y','idx')) and np.array_equal(rank[:,0]<=32,z['masks'][:,0]) and np.array_equal(a['good'],a['maskcmp']) and (no[:,None]==(rank>32875)).all()
 for j,name in enumerate(['DD','P376']):
  r=rank[:,j];print(name,'median',np.median(r[mask&~no]));
  for subset,q in [('hard',mask),('other',~mask)]:
   for band,h in [('1-32',r<=32),('33-512',(r>32)&(r<=512)),('513+',(r>512)&~no),('absent',no)]+[(f'random@{m}',1-np.prod(1-num[y,None]/(32875-np.arange(m)),axis=1))for m in [32,512]]:
    def frac(w):
     B=lambda t:np.bincount(y,t,minlength=C);m=B(q*w*h)*100;n=B(q*w);u=m[sel].sum(1);v=n[sel].sum(1);return [m.sum()/n.sum(),*np.percentile(u[v>0]/v[v>0],[2.5,97.5])]
    row=[k+1,name,subset,band,q.sum(),(q*h).sum(),*frac(1.),*frac(loss)];rows.append(row)
    if subset=='hard':print(band,round(row[5],2),np.round(row[6:],2))
with open('effects974.csv','w',newline='')as f:csv.writer(f).writerows(rows)
