from pathlib import Path as P
import hashlib,numpy as np,csv
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','set','route','k','measure','n','pct','low','high']]
for k in range(2):
 a=np.load(f'p975{k}.npz');z=np.load(f'../P974/p974c{k}.npz');h=np.load(f'../P973/p973{k}.npz');y=a['y'];C=len(set(y));draw=np.random.default_rng(42).integers(C,size=(10000,C));r=a['rank'].astype(int);N=len(y);q=np.arange(N);n=z['counts'];L=32875
 assert all(np.array_equal(a[i],t[i])for i in ('idx','y')for t in (z,h));assert a['code']==sha('p975.py') and a['ref']==sha(f'../P974/p974c{k}.npz') and np.array_equal(r[q,:,y],z['rank'])
 print('ext cost, ties',k,a['elapsed'],a['peak'],a['ties'].max(),((a['ties']>1)&(r<=512)).sum())
 surv=np.column_stack([np.ones(C),np.cumprod(np.maximum(0.,1-n[:,None]/(L-np.arange(L))),axis=1)])
 for label,mask in [('hard',h['hard']),('all',np.ones(N,bool))]:
  def emit(route,m,key,v):
   B=lambda u:np.bincount(y[mask],u[mask],minlength=C);s=B(v*100);b=B(np.ones(N));u=s[draw].sum(1);d=b[draw].sum(1);row=[k+1,label,route,m,key,mask.sum(),s.sum()/b.sum(),*np.percentile(u[d>0]/d[d>0],[2.5,97.5])];rows.append(row)
   if label=='hard':print(route,m,key,np.round(row[-3:],2))
  for j,route in enumerate(['DD','P376']):
   t=r[q,j,y];emit(route,0,'mid_survival',(surv[y,t]+surv[y,t-1])/2)
   for m in [32,512]:
    hit=(t<=m).astype(float);wrong=((r[:,j]<=m).sum(1)-hit)/(C-1);rand=1-surv[y,m];emit(route,m,'hit',hit);emit(route,m,'vs_random',hit-rand);emit(route,m,'vs_wrong',hit-wrong)
    if j:emit(route,m,'vs_DD',hit-(r[q,0,y]<=m))
with open('effects975.csv','w',newline='') as f:csv.writer(f).writerows(rows)
