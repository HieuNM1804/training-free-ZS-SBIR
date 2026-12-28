from audit import *
from access import get
key=sys.argv[1]; roles='CLIP DD support lower isotropic rotated radial'.split()
rows=[['split','role','mAP','P','ties_pct','AP_direct','delta','lo','hi','won','C','up','down','fix','break','new','gone','same','all']]; tests=[];classes=[];counts=[]
for k in (0,1):
 p=A/key/str(k)
 if not (p/'checksums.json').exists():continue
 f=p/'checks352.json';None if f.exists() else get('/kaggle/working/'+key+'/'+str(k)+'/'+f.name,f)
 ck=json.loads(f.read_text())['route352'];assert all(v['tol'] for v in ck.values());print('checks',ck)
 m,y,x=read(p);x[:,:,4:]/=100;j=np.array(m['indices']);a,b,u=read(A.parent/'P249'/'med249a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery']);err=x[:,:2,0]-u[j][:,[0,4],0];print('drift',err.mean(0),abs(err).max(0));assert abs(err.mean(0)).max()<.01
 z=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]).reshape(len(y),6,32)
 d=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'][j];tail=d>512
 ev=A.parent/'P295'/f'eval{k}.npz';data=np.load(ev);assert np.array_equal(data['q'][j],y)
 true=data['w'][y];enter=(z==true[:,None,None]).any(-1);old=enter[:,0];assert np.count_nonzero(old!=((d>0)&(d<=32)))<3
 for u_,name in enumerate(roles[1:]):
  new=enter[:,u_];gain=(new&~old);loss=(old&~new);delta=x[:,u_+1,0]-x[:,1,0]
  counts.append([k+1,name,sum(true>=0),sum(old),sum(new),sum(gain),sum(loss),sum(tail),sum(tail&new),x[tail,u_+1,0].mean(),delta[gain].sum()/len(y),delta[loss].sum()/len(y)])
 for c in range(len(m['names'])):
  classes.append([k+1,m['names'][c],*x[y==c,:,0].mean(0)])
 for i,name in enumerate(roles):
  d=x[:,i,0]-x[:,1,0];row=[k+1,name,*x[:,i,:4].mean(0),*ci(d,y),*x[:,i,4:].mean(0)];rows.append(row);print(k+1,name,np.round(row[2:11],4),np.round(row[13:17],2))
  tests.append([k+1,name,*ci(x[:,2,0]-x[:,i,0],y)])
if len(rows)>1:
 table(A/'scores.csv',rows);table(A/'class_ap.csv',[['split','class',*roles],*classes]);table(A/'vs.csv',[ ['split','ref','delta','lo','hi','won','C','up','down'],*tests])



if len(counts):table(A/'tail.csv',[['split','role','covered','base32','new32','in','out','tail','tail32','tailAP','gain_in','gain_out'],*counts])




