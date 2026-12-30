from pathlib import Path as P
import csv,hashlib,json,numpy as np
rows=[];inputs={}
def load(path):
 inputs[path]=hashlib.sha256(P(path).read_bytes()).hexdigest();return np.load(path)
for k,C in enumerate([25,21]):
 a=load(f'../P1014/p1014{k}.npz');b=load(f'../P609/assess609v{k}.npz');h=load(f'../P376/{k}.npz');m=load(f'../P609/score609{k}.npz');y=a['y'];s=b['src'];r=h['ranks'][:,2].astype(float);v=a['O'][:,0];e=1-a['O'][:,8];n=len(y)
 assert all(np.array_equal(y,l['y'])for l in [b,h]) and all(a[z]==m[z] for z in ('qsha','psha')) and (r>=0).all() and len(np.unique(s))==C*100
 sel=np.random.default_rng(42).integers(C,size=(10000,C));g=np.full((n,3,3),np.nan);L=np.flatnonzero(r>32);idx=L[s[L].argsort()]
 for I in np.split(idx,np.where(np.diff(s[idx]))[0]+1):
  for i in I:
   J=I[I!=i];R=np.maximum(r[i]/r[J],r[J]/r[i]);
   for j,T in enumerate([J,J[R<=2],J[R>=8]]):
    if len(T):
     g[i,j,:2]=[abs(x[i]-x[T]).mean() for x in (v,e)];T=T[r[T]!=r[i]]
     if len(T):g[i,j,2]=.5-.5*np.sign((v[T]-v[i])*(r[T]-r[i])).mean()
 np.savez_compressed(f'anchors{k}.npz',stats=g,y=y)
 for name,D in zip(['all','close','far','same_anchor_far_minus_close'],[g[:,0],g[:,1],g[:,2],g[:,2]-g[:,1]]):
  for metric,x in zip(['abs_AP','abs_residual','concordance'],D.T):
   J=np.isfinite(x);u=np.bincount(y[J],x[J]*100,minlength=C);den=np.bincount(y[J],minlength=C)[sel].sum(1);z=den>0;lo,hi=np.percentile(u[sel].sum(1)[z]/den[z],[2.5,97.5]);row=[k+1,name,metric,J.sum(),len(np.unique(s[J])),len(np.unique(y[J])),u.sum()/J.sum(),lo,hi];rows.append(row)
   if metric=='abs_AP' or name=='all':print(*row[:6],np.round(row[6:],3))
with open('results.csv','w',newline='')as f:
 wr=csv.writer(f);wr.writerow('split group metric n sources classes estimate lo hi'.split());wr.writerows(rows)
P('inputs.json').write_text(json.dumps(inputs,indent=2))
