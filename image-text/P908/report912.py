from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['ext','anchor','list','metric','n','coverage','triples','positive','negative','difference','lo','hi','classes_positive']]
for k,n in enumerate([25,21]):
 a=np.load(f'p912{k}.npz');b=np.load(f'../P902/p903{k}.npz');y=b['y'];assert str(a['code'])==sha('p912.py') and str(a['src'])==sha(f'p910{k}.npz') and (np.bincount(y)==40).all()
 assert sha(f'p912{k}.npz')==['f8cd575be1b1c648f83de70f908a856db7f1b5c6144153b377ba3d1c7f8e34d2','c28cae4a588030f2e25bc9ee346a032d40905783d7a69c109251187b9c745581'][k]
 idx=np.random.default_rng(42).integers(n,size=(10000,n));Z=a['Z'];assert Z.shape==(len(y),4,2,4)
 for j in range(4):
  ok=a['n'][:,j]>0;v=Z[ok,j];assert np.isfinite(v).all() and np.isnan(Z[~ok,j]).all();w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);assert den.min()>0
  for t,name in enumerate(['same','strength','match_log','tie']):
   x,z=v[:,:,t].T;u=np.bincount(y[ok],weights=x-z,minlength=n);row=[k+1,['P376','R'][j//2],['all','200'][j%2],name,ok.sum(),ok.mean(),a['n'][:,j].sum(),x.mean(),z.mean(),(x-z).mean(),*np.percentile(u[idx].sum(1)/den,[2.5,97.5]),(u>0).sum()];rows.append(row);print(*row[:5],*np.round(row[7:12],6))
with open('matched.csv','w',newline='')as f:csv.writer(f).writerows(rows)
