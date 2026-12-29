import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

C=T.double();C=C-C.mean(0);K=C.T@C;e=t.linalg.eigvalsh(K);print('spec',e[0].item(),e[-1].item());assert e[0]>0
eigenvalues,V=t.linalg.eigh(K);U=t.linalg.solve(K,C.T).T
X=P[:N,0];Q=load('q')[:,0];errs=[]
def recover(x,one=False):
 h=x.double();w=post(x[0])[None] if one else post(x)
 a=w.double().log();b=(90*h@T.double().T).softmax(1).log()
 def inv(m):return (m-m.mean(1,keepdim=True))@U/90
 d=inv(a);z=inv(b);r=d-h
 errs.append(t.stack([r.square().sum(1),(r@V[:,0]).square(),(z-h).square().sum(1),((h@V[:,0])**2)],1).cpu())
 return t.stack([x,d.float(),z.float()],0)
Y=t.cat([recover(x) for x in X.split(512)],1)

def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

res=[];checks=[]
for i,q in enumerate(Q):
 f=recover(q[None],True)[:,0];scores=t.stack([g@r for g,r in zip(Y,f)]).cpu();a=evaluate(scores,int(y[i]));res.append(a.numpy())
 if i in (0,len(y)-1):
  gt=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100);checks.append(float(abs(gt[:,0]-a[0]).max()))
assert max(checks)<2.e-5
np.savez_compressed('d645v.npz',err=t.cat(errs).numpy(),v=res,checks=checks,idx=idx,y=y,L=eigenvalues.cpu().numpy(),N=N);print('done')
