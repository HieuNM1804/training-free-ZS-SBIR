from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','model','test','classes','value','low','high','min_leave','max_leave']]; cls=[['ext','model','class','test','value']]
for k in (0,1):
 folder=P('../P964');a,b=[np.load(folder/f'p{n}{k}.npz') for n in (967,968)];v=json.loads((folder/'sha256.json').read_text());assert all(sha(folder/f)==h for f,h in v.items());assert all(np.array_equal(a[i],b[i])for i in ('ref','idx','y'));y=a['y'];u=b['rows'][:,0].astype(float)*100;C=len(set(y));assert np.all(np.bincount(y)==40);sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,m in enumerate(('P376','DD')):
  base=u[:,j];z=u[:,2+4*j:6+4*j];d=z-base[:,None];x=1-a['delta'][:,j,1].astype(float);r=d[:,1]
  def emit(key,f):
   vals=np.array([f(y==i) for i in range(C)]);bs=np.nanmean(vals[sel],1);lv=(np.nansum(vals)-np.nan_to_num(vals))/(np.isfinite(vals).sum()-np.isfinite(vals));row=[k+1,m,key,np.isfinite(vals).sum(),np.nanmean(vals),*np.percentile(bs,[2.5,97.5]),lv.min(),lv.max()];rows.append(row);print(*row[:4],np.round(row[4:],4));cls.extend([[k+1,m,i,key,w] for i,w in enumerate(vals)])
  def auc(q):
   p=x[q&(r>0)];n=x[q&(r<0)];return (0.5+0.5*np.sign(p[:,None]-n)).mean() if p.size*n.size else np.nan
  emit('auc',auc)
  for key,t in [('base',base),('reverse',r),('ceiling1',r.clip(min=0)),('ceiling3',d[:,:3].max(1).clip(min=0)),('ceiling4',d.max(1).clip(min=0)),('abs4',np.maximum(z.max(1),base))]:emit(key,lambda q:t[q].mean())
  for s in [1,-1]:emit('size'+str(s),lambda q:abs(r[q&(r*s>0)]).mean()if (q&(r*s>0)).any() else np.nan)
for key,table in [('classes',cls),('effects',rows)]:
 with open(key+'971.csv','w',newline='')as f:csv.writer(f).writerows(table)
