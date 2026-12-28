from pathlib import Path
import sys,csv,numpy as np,hashlib,json
D=Path(__file__).resolve().parent;B=D.parent/'P558';sys.path.insert(0,str(B))
from audit import ci
rows=[['ext','group','n','group_delta','contribution','lo','hi','positive_contribution','negative_contribution']]
for k in [0,1]:
 f=B/f'terms{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((B/'manifest.json').read_text())[f.name]
 a=np.load(f);y=a['y'];m=a['scores'].astype(float);b,d=m[:,0,:2].T*100;v=d-b;u,w=m[:,2,:2].T.astype(bool)
 assert len(y)==[1000,840][k] and (np.bincount(y)==40).all()
 total=0;print('ext',k+1, 'DD',b.mean(),'candidate',d.mean(),'oracle',np.maximum(b,d).mean())
 for tag,mask in [('lost',u&~w),('fixed',~u&w),('both_correct',u&w),('both_wrong',~u&~w),('flipped',u!=w),('unchanged',u==w),('all',y>=0)]:
  mu,lo,hi,_,_,up,down=ci(mask*v,y);rows.append([k+1,tag,int(mask.sum()),v[mask].mean(),mu,lo,hi,up,down]);print(tag,mask.sum(),np.round([mu,lo,hi,up,down],4))
  if tag in ['lost','fixed','both_correct','both_wrong']:total+=mu
 assert abs(total-v.mean())<1e-9 and (u!=w).sum()==[37,59][k]
with (D/'delta.csv').open('w',newline='')as g:csv.writer(g).writerows(rows)
