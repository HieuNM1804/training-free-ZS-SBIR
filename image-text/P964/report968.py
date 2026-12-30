from pathlib import Path as P
import csv,numpy as np,hashlib,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','base','sector','subset','n','baseline','mAP','delta','low','high','better','worse','classes_up']]
for k in (0,1):
 a=np.load(f'p968{k}.npz');m=np.load(f'p966{k}.npz');r=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t[i],a[i])for t in [m,r]for i in ['idx','y']);assert a['code']==sha('p968.py') and m['code']==sha('p966.py') and a['ref']==sha(f'p966{k}.npz') and a['b']==sha(f'../P930/p931b{k}.npz');print('cost',k,a['elapsed'],a['peak'],'err',max(a['err']));v=a['rows'][:,0,:].astype(float)*100;assert np.array_equal(v[:,:2],r['ap'][:,[3,5]].astype(float)*100)
 for j,route in enumerate(['P376','DD']):
  valid=r['R'][:,j,0]>=0
  for g,sector in enumerate(['patch','reverse','both_pos','both_neg']):
   for label,ix in [('all',np.ones(len(y),bool)),('matched',valid),('unmatched',~valid)]:
    if not ix.any() or (label=='matched' and ix.all()):continue
    n=np.bincount(y[ix],minlength=C);b=v[ix,j];f=v[ix,2+4*j+g];d=f-b;L=np.bincount(y[ix],weights=d,minlength=C);den=n[sel].sum(1);num=L[sel].sum(1);ci=np.percentile(num[den>0]/den[den>0],[2.5,97.5]);row=[k+1,route,sector,label,len(d),b.mean(),f.mean(),d.mean(),*ci,sum(d>0),sum(d<0),sum(L>0)];rows.append(row)
    if label=='all' or sector=='reverse':print(*row[:5],np.round(row[5:10],4),*row[10:])
with open('effects968.csv','w',newline='')as f:csv.writer(f).writerows(rows)
