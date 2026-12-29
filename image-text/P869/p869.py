import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p')[:N,0];T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
def run(fn):
 Q=load('q');assert len(Q)==len(y);values=[];checks=[]
 for i,q in enumerate(Q):
  scores=fn(q).cpu();val=evaluate(scores,int(y[i]));values.append(val.numpy())
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002
 return np.array(values),checks

u=1/len(T)
def cap(a):
 v,i=a.topk(2);d=(v[...,0]-v[...,1]);return d,i[...,0],((a.square().sum(-1)-2*d*v[...,0]+d.square())/(1-d).square()-u).clamp_min(1e-12).sqrt()/(a.square().sum(-1)-u).clamp_min(1e-12).sqrt()
p=post(P);dp,ip,rp=cap(p)
def score(q):
 a=post(q[0]);dq,iq,rq=cap(a);s=p@a;qc=(s-dq*p[:,iq])/(1-dq);pc=(s-dp*a[ip])/(1-dp)
 return t.stack([s,qc,pc,u+(s-u)*rq,u+(qc-u)/rq,u+(s-u)*rp,u+(pc-u)/rp])
scores,checks=run(score)
np.savez_compressed('p869.npz',scores=scores,checks=checks,y=y,idx=idx,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
