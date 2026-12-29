import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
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

import time
mu=(G.mean((0,1))-R.mean((0,1,2)))/2
photo=post(P[:N,0]);aligned=post(P[:N,0]-mu)
logits=90*(T@mu);ratio=photo@(-logits).exp();assert ratio.min()>0
Z=[]
def score(q):
 x=q[0];w=post(x);dd=photo@w;new=aligned@post(x+mu);const=w@logits.exp();repro=dd/(ratio*const);photoonly=dd/ratio
 Z.append(t.stack([abs(repro-new).max(),const,new.max(),photoonly.max()]))
 return t.stack([dd,new,repro,photoonly/logits.max().exp()])
t.cuda.synchronize();t0=time.monotonic();scores,checks=run(score);t.cuda.synchronize();ms=1000*(time.monotonic()-t0)/len(scores)
z=t.stack(Z).cpu().numpy();print('maxerr',z[:,0].max(),ms);assert z[:,0].max()<2e-5
np.savez_compressed('d634.npz',scores=scores,y=y,idx=idx,checks=checks,z=z,ms=ms,peak=t.cuda.max_memory_allocated(),ratio=np.percentile(ratio.cpu().numpy(),[0,25,50,75,100]));print('done')
