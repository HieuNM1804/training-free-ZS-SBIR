from pathlib import Path as P
import json, numpy as np,csv,hashlib
rows=[];inputs={}
def load(path):
 inputs[path]=hashlib.sha256(P(path).read_bytes()).hexdigest();return np.load(path)
for k,C in enumerate([25,21]):
 a=load(f'../P1014/p1014{k}.npz');b=load(f'../P609/assess609v{k}.npz');h=load(f'../P376/{k}.npz');m=load(f'../P609/score609{k}.npz');y=a['y'];s=b['src'];r=h['ranks'][:,2];v=a['O'][:,0];e=v-h['scores'][:,k,0];n=len(y)
 assert all(np.array_equal(y,l['y'])for l in [b,h]) and all(a[z]==m[z] for z in ('qsha','psha')) and (r>=0).all() and len(np.unique(s))==C*100
 sel=np.random.default_rng(42).integers(C,size=(10000,C));g=np.unique(np.c_[s,r],axis=0,return_inverse=True)[1].reshape(-1);u=np.bincount(g)[g];w=np.bincount(g,v)[g]/u
 D=np.zeros((n,2));ix=np.argsort(g);split=np.split(ix,np.where(np.diff(g[ix]))[0]+1)
 for I in split:
  if len(I)>1:
   for j,x in enumerate((v,e)):D[I,j]=abs(x[I,None]-x[I]).sum(1)/(len(I)-1)
 for name,M in [('1',r==1),('2-32',(r>1)&(r<=32)),('33+',r>32),('absent',r==0)]:
  J=M&(u>1)&(r>0);frac=((w[J]-v[J])**2).sum()/((v[J]-v[J].mean())**2).sum() if J.sum()>1 and np.std(v[J]) else np.nan
  def boot(x):
   U=np.bincount(y[J],100*x[J],minlength=C);N=np.bincount(y[J],minlength=C);den=N[sel].sum(1);q=den>0
   return [U.sum()/J.sum(),*np.percentile(U[sel].sum(1)[q]/den[q],[2.5,97.5])]if J.any() else [np.nan]*3
  row=[k+1,name,M.sum(),(1-v[M]).sum()*100/n,J.sum(),len(np.unique(y[J])),len(np.unique(s[J])),frac,*boot(D[:,0]),*boot(D[:,1])];rows.append(row);print(row[:2],np.round(row[2:],4))
with open('results.csv','w',newline='')as f:
 wr=csv.writer(f);wr.writerow('split rank n loss matched classes sources var_frac gap lo hi delta_gap dlo dhi'.split());wr.writerows(rows)
P('inputs.json').write_text(json.dumps(inputs,indent=2))
