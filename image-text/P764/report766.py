from pathlib import Path
import numpy as np,hashlib,csv
f,g=[np.load(f'p766{k}.npz')for k in (0,1)];assert all(z['code']==hashlib.sha256(Path('p766.py').read_bytes()).hexdigest()for z in [f,g]);assert f['ref']==g['ref'];a=np.r_[f['idx'],g['idx']];assert np.array_equal(np.sort(a),np.arange(2656));ix=np.argsort(a);ap=np.vstack([f['ap'],g['ap']])[ix].astype(float)*100;t=np.vstack([f['top'],g['top']])[ix];print('replay',ap[:,0].mean(),max(f['gaps']),max(g['gaps']));r=np.random.default_rng(42).integers(0,83,(10000,83));rows=[['arm','nwords','dominant','fraction','AP','vs','diff','lo','hi','top1change']]
for j,m in enumerate(['native','native_dropweak','dual','dual_dropweak','dual_dropstrong','dual_droprandom','dual_dropnormal','dual_dropSV']):
 ref=0 if j<2 else 2;u,b=np.unique(t[:,j],return_counts=True);d=(ap[:,j]-ap[:,ref]).reshape(83,32).mean(1);row=[m,len(u),int(b.max()),b.max()/2656,ap[:,j].mean(),ref,d.mean(),*np.quantile(d[r].mean(1),[.025,.975]),(t[:,j]!=t[:,ref]).mean()];print(row[0],row[1:3],np.round(row[3:],4));rows.append(row)
with open('results766.csv','w',newline='')as file:csv.writer(file).writerows(rows)
