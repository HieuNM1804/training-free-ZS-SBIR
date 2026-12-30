from pathlib import Path as P
import csv,hashlib,numpy as np
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','term','avg','lo','hi','positive','negative','classes_positive','mean_abs']]
for k in range(2):
 a=np.load(f'p970{k}.npz');b=np.load(f'p968{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));d=a['d']*100
 assert sha('p970.py')==a['code'] and sha(f'p968{k}.npz')==a['ref'] and all(np.array_equal(a[i],b[i])for i in ['y','idx']);r=b['rows'][:,0].astype(float);err=max(abs(d.sum(1)/100-(r[:,3]-r[:,0])));assert err<1e-6
 print('time/error',k,a['elapsed'],err,a['peak']);n=np.bincount(y,minlength=C);R=a['R'];assert np.allclose(R[:,:,:3].sum(2)/np.maximum(R[:,:,3],1),r[:,[0,3]],atol=1e-6,rtol=0)
 def emit(key,v):
  t=np.bincount(y,v,minlength=C);bs=t[sel].sum(1)/n[sel].sum(1);row=[k+1,key,v.mean(),*np.percentile(bs,[2.5,97.5]),sum(v>0),sum(v<0),sum(t>0),abs(v).mean()];rows.append(row);print(*row[:2],np.round(row[2:],5))
 for key,v in zip(['first','2_to_10','later','denominator'],d.T):emit(key,v)
 net=(r[:,3]-r[:,0])*100;emit('early',d[:,:2].sum(1));emit('net',net);emit('positive',net.clip(min=0));emit('negative',net.clip(max=0));emit('cancellation',abs(d).sum(1)-abs(d.sum(1)))
with open('effects970.csv','w',newline='')as f:csv.writer(f).writerows(rows)
