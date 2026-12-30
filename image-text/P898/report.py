from pathlib import Path
import numpy as np,csv,json,hashlib,os
os.chdir(Path(__file__).resolve().parent)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[['Ext','read','term','delta','lo','hi']];sources={}
for k,n in enumerate((25,21)):
 f=Path(f'../P896/p897{k}.npz');sources[str(f)]=sha(f);assert sha(f)==json.loads((f.parent/'sha256.json').read_text())[f.name];a=np.load(f)
 w=np.eye(n)[np.random.default_rng(42).integers(n,size=(10000,n))].sum(1);w=np.vstack([np.ones(n),w]);W=w[:,:,None]*w[:,None,:];W[:,range(n),range(n)]=0;W/=W.sum((1,2))[:,None,None]
 for j,name in zip([2,5,8],['visual','601','32875']):
  G=a['cross'][j,1,[0,3]];e=a['totals'][j,1,[0,3]];assert (e>0).all();M=e[:,:,None]*e[:,None,:];K=G/M;v=(M[1]-M[0])*K.mean(0);d=M.mean(0)*(K[1]-K[0]);assert abs(v+d-G[1]+G[0]).max()<1e-9
  vals={'error_count':(w@(e[1]-e[0]))/n}
  for m,b in [('quantity',v),('composition',d),('total',v+d)]: vals[m]=np.einsum('hij,ij->h',W,b)
  for m,t in vals.items():
   rows.append([k+1,name,m,t[0],*np.percentile(t[1:],[2.5,97.5])]);print(k+1,name,m,*np.round(rows[-1][-3:],5))
with open('parts.csv','w',newline='') as f:csv.writer(f).writerows(rows)
sources.update({x:sha(Path(x)) for x in ['report.py','parts.csv','plan.md']});Path('sha256.json').write_text(json.dumps(sources,indent=2))
