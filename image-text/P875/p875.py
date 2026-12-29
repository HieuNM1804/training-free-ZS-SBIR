import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
def run(fn):
 assert len(Q)==len(y);values=[];checks=[]
 for i,q in enumerate(Q):
  scores=fn(q).cpu();val=evaluate(scores,int(y[i]));values.append(val.numpy())
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002
 return np.array(values),checks
import base64,zlib
a=np.load('p871.npz');assert np.array_equal(a['idx'],idx) and np.array_equal(a['y'],y);f=Path('features871.bin');assert hashlib.sha256(f.read_bytes()).hexdigest()==str(a['sha'])
X=t.from_numpy(np.memmap(f,mode='c',dtype='<f4').reshape(N+len(y),-1)).cuda();P=X[:N,2560:3072];Q=X[N:];A=post(P.contiguous())
Z=T-T.mean(0);H=Z.T@Z;import torch.nn.functional as F
L0=t.linalg.cholesky(H.double()).float()
def ab(x):
 n0,cut0,_,n1=x[...,:2048].split(512,-1);return F.normalize(t.stack([n0-cut0,n1-cut0],-2)@L0,dim=-1)
U=ab(X[:N]);margins=[];audit=[]
def score(q):
 z=ab(q);d=(z@U.flatten(0,1).T).reshape(2,N,2).transpose(1,2).reshape(4,N);base=post(q[:3072].reshape(6,512)[[5,3]])@A.T
 return t.cat([base,d,-d])
def measured():
 scores=[];checks=[]
 for j,q in enumerate(Q):
  s=score(q).cpu();gt=int(y[j]);v=evaluate(s,gt);scores.append(v.numpy());keep=labs==gt;margins.append((s[:,keep].mean(1)-s[:,~keep].mean(1)).numpy())
  if j in (0,len(Q)-1):
   kd=metrics.evaluate_batch([(row,gt)for row in s],labs,200 if k else 0,200 if k else 100)[:,0];checks.append(float(abs(kd-v[0]).max()));assert max(checks)<.00002
   u=F.normalize(t.stack([q[:512]-q[512:1024],q[1536:2048]-q[512:1024]])@Z.T,dim=-1);z0=X[:12];o=F.normalize(t.stack([z0[:,:512]-z0[:,512:1024],z0[:,1536:2048]-z0[:,512:1024]],1)@Z.T,dim=-1);w=(u@o.flatten(0,1).T).reshape(2,12,2).transpose(1,2).reshape(4,12);audit.append(float(abs(s[2:6,:12]-w.cpu()).max()));assert max(audit)<1e-4
 return np.array(scores),checks
scores,checks=measured()
np.savez_compressed('p875.npz',scores=scores,margins=margins,checks=checks,audit=audit,y=y,idx=idx,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cache=str(a['sha']));print('done')
