from audit import *
from data236 import read as ref
rows=[['split','role','mAP','P','tie','delta','lo','hi','won','C','up','down','miss','fix','break','new','gone','same','all']]
for k in range(2):
 p=A/'pos275a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);x[:,:,4:]/=100;j=np.array(m['indices']);a,b,u=read(A.parent/'P241'/'pair241a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery']);ck=json.loads((p/'checks275.json').read_text())['route275'];assert all(t['tol']for t in ck.values());print('checks',max(t['rank']for t in ck.values()))
 _,yo,o,h,v,*_=ref(k);err=x[:,:2,0]-u[j][:,[0,4],0];print('control',err.mean(0),abs(err).max(0));assert abs(err.mean(0)).max()<.01
 for i,name in enumerate(['CLIP','Route','local','shuffle','inverse','pnorm','content']):
  d=x[:,i,0]-x[:,1,0];row=[k+1,name,*x[:,i,:3].mean(0),*ci(d,y),d[v[j]&~h[j,0]].mean(),*x[:,i,4:].mean(0)];rows.append(row);print(k+1,name,np.round(row[2:8],4),np.round(row[12:17],2))
 for b in [3,4,5,6]:print('local vs',b,np.round(ci(x[:,2,0]-x[:,b,0],y)[:3],4))
 print('equivalence',np.abs(x[:,6,0]-x[:,2,0]).mean())
if len(rows)>1:table(A/'scores.csv',rows)
