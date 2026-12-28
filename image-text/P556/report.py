from pathlib import Path
import csv,sys,numpy as np
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'P298'))
from audit import ci,read
rows=[['ext','quantity','unit','n','value','low','high']]
for k in [0,1]:
 v=np.load(A.parent/f'P298/{k}.npz');z=np.load(A.parent/f'P376/{k}.npz');m,y,x=read(A.parent/'P288/rank288a'/str(k));b=x[:,0];assert np.array_equal(y,v['y']) and np.array_equal(y,z['y'])
 closed,_,correct=v['x'].T.astype(float)*100;tail=z['ranks'][:,0]>512;assert np.array_equal(np.load(A.parent/f'P289/{k}/rank289.npz')['q']>512,tail)
 for key,d in [('list_minus_DD',closed-b),('true_minus_DD',correct-b),('true_minus_list',correct-closed),('tail_contribution_true_minus_DD',tail*(correct-b))]:
  rows.append([k+1,key,'mAP points',len(b),*ci(d,y)[:3]])
 deficit=100-100*z['scores'][:,k,0].astype(float);_,j=np.unique(y,return_inverse=True);w=np.bincount(j,deficit*tail);h=np.bincount(j,deficit);i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
 rows.append([k+1,'tail_share_of_deficit','percent',tail.sum(),100*w.sum()/h.sum(),*np.percentile(100*w[i].sum(1)/h[i].sum(1),[2.5,97.5])])
with (A/'diagnostics.csv').open('w',newline='') as f: csv.writer(f).writerows(rows)
