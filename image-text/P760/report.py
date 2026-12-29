from pathlib import Path
import numpy as np,csv,json,hashlib
from scipy.stats import rankdata
f,g=[np.load('p760%d.npz'%k) for k in range(2)];print('diff',np.max(abs(f['D']-g['D'])));assert all(z['code']==hashlib.sha256(Path('p760.py').read_bytes()).hexdigest() for z in [f,g]);names=json.load(open('../P717/names.json'));p=f['D'].reshape(19,5,3);v=list(csv.DictReader(open('../P720/search.csv')));r=[row for row in v if row['arm'].endswith('_p')];assert len(r)==95 and all(w['name']==names[i]for w,i in zip(r,f['I'].repeat(5)));rows=[['test','selector','mean','lo','high']];idx=np.random.default_rng(42).integers(0,19,(10000,19))
def add(task,j,x):
 row=[task,j,x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])];print(task,j,np.round(row[2:],4));rows.append(row)
for col in ['delta_own','delta_all']:
 y=np.array([float(w[col])for w in r]).reshape(19,5);z=np.c_[np.zeros(19),y];risk=[]
 for j,s in enumerate(['pair','single','shuffle']):
  h=p[:,:,j];a=rankdata(h,axis=1);b=rankdata(y,axis=1);v=((a-3)*(b-3)).sum(1)/(np.linalg.norm(a-3,axis=1)*np.linalg.norm(b-3,axis=1));print('ties',np.isnan(v).sum());v=np.nan_to_num(v);risk.append(v);add(col+' rho',s,v);add(col+' sign',s,((h>0)==(y>0)).mean(1));add(col+' AP',s,z[np.arange(19),np.c_[np.zeros(19),h].argmax(1)])
 for j in [1,2]:add(col+' paired rho',str(j),risk[0]-risk[j])
with open('results.csv','w',newline='')as o:csv.writer(o).writerows(rows)
