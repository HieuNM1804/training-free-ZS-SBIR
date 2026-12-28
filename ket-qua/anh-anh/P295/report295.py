from audit import *
from access import get
key=sys.argv[1]; roles='CLIP DD strongest weakest mean pre_mlp norm'.split()
rows=[['split','role','mAP','P','ties_pct','AP_direct','delta','lo','hi','won','C','up','down','fix','break','new','gone','same','all']]; tests=[];classes=[];counts=[]
for k in (0,1):
 p=A/key/str(k)
 if not (p/'checksums.json').exists():continue
 f=p/'checks295.json';get('/kaggle/working/'+key+'/'+str(k)+'/'+f.name,f)
 ck=json.loads(f.read_text())['route295'];assert all(v['tol'] for v in ck.values());print('checks',ck)
 m,y,x=read(p);x[:,:,4:]/=100;j=np.array(m['indices']);a,b,u=read(A.parent/'P249'/'med249a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery']);err=x[:,:2,0]-u[j][:,[0,4],0];print('drift',err.mean(0),abs(err).max(0));assert abs(err.mean(0)).max()<.01
 z=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]).reshape(len(y),60)
 d=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'][j];tail=d>512
 ev=A/f'eval{k}.npz';get(f'/kaggle/working/rank288a/{k}/eval.npz',ev)
 if ev.exists():
  true=np.load(ev)['w'][y];count=int(sum(((z[:,:32]==true[:,None]).any(1))&tail));print('tail32',count);counts.append([k+1,int(tail.sum()),count,*x[tail,:,0].mean(0)])
 print('tail',sum(tail),x[tail,:,0].mean(0))
 for c in range(len(m['names'])):
  classes.append([k+1,m['names'][c],*x[y==c,:,0].mean(0)])
 for i,name in enumerate(roles):
  d=x[:,i,0]-x[:,1,0];row=[k+1,name,*x[:,i,:4].mean(0),*ci(d,y),*x[:,i,4:].mean(0)];rows.append(row);print(k+1,name,np.round(row[2:11],4),np.round(row[13:17],2))
  tests.append([k+1,name,*ci(x[:,2,0]-x[:,i,0],y)])
if len(rows)>1:
 table(A/'scores.csv',rows);table(A/'class_ap.csv',[['split','class',*roles],*classes]);table(A/'vs.csv',[ ['split','ref','delta','lo','hi','won','C','up','down'],*tests])



if len(counts):table(A/'tail.csv',[['split','N','to32',*roles],*counts])
