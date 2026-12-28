from audit import *
from data236 import read as old
rows=[['split','arm','n','map','precision','d','lo','hi','wins','nclass','up','down','d_miss']]
for k in range(2):
 p=A/'binding240a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);z=json.loads((p/'checks240.json').read_text())['route240'];assert all(v['tol']for v in z.values());j=np.array(m['indices']);names,yo,xo,h,v,*_=old(k);assert names==m['names'] and np.array_equal(yo[j],y) and np.all(np.bincount(y)==40)
 prev=json.loads((A.parent/'P236'/str(k)/'done.json').read_text());assert all(prev[t]==m[t]for t in ['n','gallery','psha','model']);d=x[:,:2,0]-100*xo[j][:,[0,6],0];print('control error',d.mean(0),abs(d).max(0));assert max(abs(d.mean(0)))<.01
 for i,name in enumerate(['CLIP','Route','photo_LOO','photo_self','drawing_LOO','permuted']):
  diff=x[:,i,0]-x[:,1,0];row=[k+1,name,len(y),*x[:,i,:2].mean(0),*ci(diff,y),diff[v[j]&~h[j,0]].mean()];rows.append(row);print(name,np.round(row[3:8],4),row[-1])
 print('vs self',ci(x[:,2,0]-x[:,3,0],y))
if len(rows)>1:table(A/'pilot.csv',rows)
