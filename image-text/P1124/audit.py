from pathlib import Path
import sys,csv,json,hashlib,numpy as np
D=Path(__file__).resolve().parent
V=Path(sys.argv[1]) if len(sys.argv)>1 else D.parents[1]/'visual-2/V067/full2'
rows=[];effects=[]
for i,n,g in ((1,14179,17100),(2,12694,12552)):
 f=V/f'split{i}/{n:05}.npz';hash_=hashlib.sha256(f.read_bytes()).hexdigest()
 assert json.loads(f.with_suffix('.json').read_text())['sha']==hash_
 assert json.loads((f.parent/'check.json').read_text())['nphoto']==g
 a=np.load(f);np.testing.assert_array_equal(a['index'],np.arange(n));y=a['label'];C=len(np.unique(y));m=a['modes'].tolist();R=a['source_rank']
 assert R.shape==(n,len(m)) and R.min()>=1 and R.max()<=g and C==[25,21][i-1]
 W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000);N=W@np.bincount(y)
 for z in ['CLIP','NP','FP']:
  j=m.index(z);r=R[:,j];ap=100*a['metrics'][:,j,2*(i-1)].astype(float).mean()
  row=(i,z,n,g,ap,int((r==1).sum()),int((r<=10).sum()),100*(r==1).mean(),100*(r<=10).mean(),float(np.median(r)),hash_);rows.append(row);print(i,z,*np.round(row[4:10],4))
 for base in ('CLIP','NP'):
  for k in (1,10):
   v=100*((R[:,m.index('FP')]<=k).astype(float)-(R[:,m.index(base)]<=k))
   ci=np.percentile((W@np.bincount(y,weights=v))/N,[2.5,97.5]);effects.append((i,base,k,v.mean(),*ci));print(i,base,k,np.round([v.mean(),*ci],3))
for file,head,data in [('summary','split mode n gallery class_mAP n1 n10 R1 R10 median input_sha256',rows),('effects','split baseline k FP_delta_pp lo hi',effects)]:
 with (D/(file+'.csv')).open('w',newline='')as f:
  t=csv.writer(f);t.writerow(head.split());t.writerows(data)
