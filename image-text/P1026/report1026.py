from pathlib import Path as P
import numpy as np,csv,json,hashlib
rows=[];inputs={}
def load(path):
 inputs[path]=hashlib.sha256(P(path).read_bytes()).hexdigest();return np.load(path)
for k,C in enumerate([25,21]):
 a=load(f'../P1014/p1014{k}.npz');b=load(f'../P609/assess609v{k}.npz');h=load(f'../P376/{k}.npz');m=load(f'../P609/score609{k}.npz');y=a['y'];s=b['src'];r=h['ranks'][:,2].astype(float);v=a['O'][:,0];n=len(y)
 assert all(np.array_equal(y,l['y'])for l in [b,h]) and all(a[z]==m[z] for z in ('qsha','psha')) and (r>=0).all() and len(np.unique(s))==C*100
 sel=np.random.default_rng(42).integers(C,size=(10000,C));g=np.full((n,2,4),np.nan);L=np.flatnonzero(r>32);idx=L[s[L].argsort()]
 for I in np.split(idx,np.where(np.diff(s[idx]))[0]+1):
  other=L[(y[L]==y[I[0]])&(s[L]!=s[I[0]])];assert np.unique(y[I]).size==1
  for i in I:
   for j in (0,1):
    def select(M):
     R=np.maximum(r[i]/r[M],r[M]/r[i]);return M[R>=8 if j else R<=2]
    pool=select(other);pairs=[]
    for q in select(I[I!=i]):
     u=pool[(10*r[pool]<=11*r[q])&(11*r[pool]>=10*r[q])]
     if len(u):pairs.append([abs(v[i]-v[q]),abs(v[i]-v[u]).mean(),abs(np.log(r[u]/r[q])).mean(),len(u)])
    if pairs:g[i,j]=np.mean(pairs,axis=0)
 np.savez_compressed(f'anchors{k}.npz',stats=g,y=y,idx=a['idx']);J=np.isfinite(g).all((1,2));T=g[J];A,B=(T[:,1]-T[:,0])[:,:2].T
 for name,x in [('actual',A),('matched',B),('excess',A-B),('close',T[:,0,0]-T[:,0,1]),('far',T[:,1,0]-T[:,1,1]),('abs_log_gap',T[:,:,2].mean(1))]:
  u=np.bincount(y[J],x*(1 if name=='abs_log_gap' else 100),minlength=C);den=np.bincount(y[J],minlength=C)[sel].sum(1);z=den>0;lo,hi=np.percentile(u[sel].sum(1)[z]/den[z],[2.5,97.5]);row=[k+1,name,J.sum(),len(np.unique(s[J])),len(np.unique(y[J])),u.sum()/J.sum(),lo,hi];rows.append(row);print(*row[:5],np.round(row[5:],5))
with open('results.csv','w',newline='')as f:
 wr=csv.writer(f);wr.writerow('split metric n sources classes estimate lo hi'.split());wr.writerows(rows)
P('inputs.json').write_text(json.dumps(inputs,indent=2))
