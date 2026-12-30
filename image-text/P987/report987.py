from pathlib import Path as P
import hashlib,csv,numpy as np,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','route','group','measure','queries','pairs','pct','low','high','classes_positive']]
for k in (0,1):
 a=np.load(f'p987{k}.npz');b=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p987.py') and a['ref']==sha(f'../P930/p931b{k}.npz') and all(np.array_equal(a[i],b[i]) for i in ('idx','y')) and max(a['err'])<1e-4;print('cost',k,a['elapsed'],a['peak'],max(a['err']))
 for j,route in enumerate(['P376','DD']):
  r=b['R'][:,j];o=a['O'][:,j];ok=r[:,0]>=0;d=o[:,0:1]-o[:,1:];v=np.broadcast_to(ok[:,None],d.shape[:2]);assert np.isfinite(o).all();print('brackets',route,ok.sum(),((d[:,0,5]>=0)|(d[:,1,5]<=0))[ok].sum());assert (r[ok,4]>r[ok,3]).all()and(r[ok,3]>r[ok,5]).all()
  for key,mask in [('all',v),('cos02',v&(abs(d[:,:,4])<=.02))]:
   n=mask.sum(1);hit=n>0;unit=np.bincount(y[hit],minlength=C);den=unit[sel].sum(1);X=50+50*(mask[:,:,None]*np.sign(d)).sum(1)/np.maximum(1,n[:,None]);
   for title,val in zip(['K','raw','invcon','null','visual','replay','vs_null'],[*X.T,X[:,0]-X[:,3]]):
    u=np.bincount(y[hit],val[hit],minlength=C);bs=u[sel].sum(1);row=[k+1,route,key,title,hit.sum(),n.sum(),val[hit].mean(),*np.percentile(bs[den>0]/den[den>0],[2.5,97.5]),sum(u>(0 if title=='vs_null' else 50)*unit)];rows.append(row)
    if title in ('K','vs_null','visual'):print(route,key,title,*row[4:6],np.round(row[6:9],3))
with open('effects987.csv','w',newline='')as f:csv.writer(f).writerows(rows)
