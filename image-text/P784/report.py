from pathlib import Path
import csv,json,numpy as np,hashlib
D=Path('../P376');rows=[['split','group','n','P200','AP','miss','loss_lo','loss_hi','ceiling_gain','gain_lo','gain_hi','covered','hit32']]
for k in (0,1):
 path=D/f'{k}.npz';assert json.loads((D/'manifest.json').read_text())['sha256'][path.name]==hashlib.sha256(path.read_bytes()).hexdigest();z=np.load(path);x=z['scores'].astype(float)*100;a=x[:,k,2];p=x[:,2,2];r=z['ranks'][:,2];y=z['y'];assert abs(a.mean()-[76.442223248,75.321895665][k])<1e-5
 best=x[:,k].max(1);n=np.bincount(y);idx=np.random.default_rng(42).integers(len(n),size=(10000,len(n)));den=n[idx].sum(1)
 def ci(b):
  v=np.bincount(y,weights=b);return [b.mean(),*np.percentile(v[idx].sum(1)/den,[2.5,97.5])]
 masks=[p==0,(p>0)&(p<50)&(a<50),(p>=50)&(a<50),(a>=50)&(p>0)];assert np.all(np.sum(masks,0)==1)
 for name,m in zip(['zero','low','high','good','partial','all'],masks+[masks[1]|masks[2],np.ones(len(a),bool)]):
  row=[k+1,name,m.sum(),p[m].mean(),a[m].mean(),*ci((100-a)*m),*ci((best-a)*m),sum(m&(r>0)),sum(m&(r>0)&(r<=32))];print(row[:2],np.round(row[2:],3));rows.append(row)
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
