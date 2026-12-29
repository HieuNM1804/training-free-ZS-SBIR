import numpy as np, csv, json, hashlib, itertools
from pathlib import Path
base=Path('../P376');H=json.loads((base/'manifest.json').read_text())['sha256'];R=[['split','cut','group','pair','qty','n','mean','lo','hi']]
for k in range(2):
 f=base/f'{k}.npz'; assert hashlib.sha256(f.read_bytes()).hexdigest()==H[f.name];z=np.load(f);y=z['y'];r=z['ranks'];n=int(y.max())+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));miss=(r>32).all(1);assert miss.sum()==[3253,3910][k];names=['DD','CLS','natural49','fixed50']
 for cut in [0,1]:
  scores=100*z['scores'][:,cut].astype(float)
  for low,m in [('miss',miss),('valid',z['w']>=0),('deep',(r>512).all(1))]:
   for i,j in itertools.combinations(range(4),2):
    tag=names[i]+'-'+names[j];a,b=scores[:,i],scores[:,j];g=np.sign(r[:,i]-r[:,j]);best=np.maximum(a,b);avg=(a+b)/2;pick=avg+g*(b-a)/2;D=pick-avg;room=best-avg;assert np.allclose(pick[g>0],b[g>0]);assert np.all(pick<=best+1e-9)
    def report(key,x,w=1,sel=m):
     num=np.bincount(y,weights=sel*x);den=np.bincount(y,weights=sel*w);d=den[idx].sum(1);v=num[idx].sum(1);assert den.sum()>0;row=[k+1,'all' if cut==0 else '200',low,tag,key,int(sel.sum()),num.sum()/den.sum(),*np.percentile(v[d>0]/d[d>0],[2.5,97.5])];R.append(row)
     if cut==k and (i,j)==(0,2) and low=='miss':print(k+1,key,row[5],np.round(row[6:],4))
    report('win_pct',100*(g*(b-a)>0),sel=m&(g*(b-a)!=0));report('gain',D);report('share_pct',100*D,room);report('room',room);report('lost',best-pick);report('vs_P376',pick-scores[:,2]);report('whole_vs_P376',(pick-scores[:,2])*m,sel=y>=0);report('P376',scores[:,2]);report('agreement_rank_ties',100*(g==0))
with open('results829.csv','w',newline='')as f:csv.writer(f).writerows(R)
