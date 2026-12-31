from pathlib import Path
import csv,numpy as np
D=Path(__file__).resolve().parent;rows=[]
for i in range(2):
 a=np.load(D.parent/f'P1111/words{i+1}.npz');w=a['w'];y=a['y'];p=a['src'];assert (a['gy'][p]==y).all() and len(np.unique(p))==len(p)
 ok=w[y]>=0;V=a['sketch'];F=a['photo'][p];u=np.load(D.parent/f'P1028/p1028{i}.npz');idx=a['idx'];assert (u['y'][idx]==y).all();r=u['out'][idx,4];N=len(y);j=np.arange(N);C=len(w);M=(w[None,:]>=0)&(y[:,None]!=np.arange(C));W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
 def rival(X):return np.argmax(np.where(M,X,-np.inf),1)
 def win(X,k):return 50+50*np.sign(X[j,y]-X[j,k])
 for name,mask in [('all',ok),('late',ok&(r>32))]:
  labels=y[mask];den=W@np.bincount(labels,minlength=C);sel=den>0
  for mode,X in [('N49',V[:,2]),('F49',V[:,3])]:
   q,b=rival(X),rival(F)
   for tag,k,l in [('own',q,b),('sketch',q,q),('photo',b,b)]:
    x,z=win(X,k)[mask],win(F,l)[mask];delta=z-x;tot=W@np.bincount(labels,weights=delta,minlength=C);row=[i+1,name,mode,tag,len(x),x.mean(),z.mean(),delta.mean(),*np.percentile(tot[sel]/den[sel],[2.5,97.5]),(delta>0).sum(),(delta<0).sum()];rows.append(row);print(*row[:5],np.round(row[5:],2))
with (D/'summary.csv').open('w',newline='') as f:
 t=csv.writer(f);t.writerow('split group mode rival n sketch photo diff lo hi photo_only sketch_only'.split());t.writerows(rows)
