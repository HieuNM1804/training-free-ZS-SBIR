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

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])

import time
start=time.time();S=[]
for x in Q:S.append((post(t.from_numpy(x).view(6,512).cuda())@H.T)[[3,5]].cpu())
S=t.stack(S);elapsed=time.time()-start;digest=hashlib.sha256(S.numpy().tobytes()).hexdigest();print('frozen',digest)
a=np.load('p931b.npz');src=np.load('p946.npz');assert np.array_equal(idx,src['idx']);out=[]
err=[]
for i,j in enumerate(src['sources']):
 assert j>=0 and labs[j]==int(y[i]);row=[]
 for n in [N,200]:
  order=((1+S[i])*.5).clamp(t.finfo(t.float32).eps,1).topk(n).indices;hit=(labs[order]==int(y[i])).float();other=t.stack([h[o!=int(j)][:n-1] for h,o in zip(hit,order)])
  def ap(h):return (h*h.cumsum(1)/t.arange(1,n+1)).sum(1)/h.sum(1).clamp_min(1)
  f=t.cat([t.ones((2,1)),other],1);b=ap(hit);first=ap(f);assert t.all(first>=b-2e-6)
  if i in (0,len(y)-1):
   kd=metrics.evaluate_batch([(u,int(y[i])) for u in S[i]],labs,n if n==200 else 0,200 if n==200 else 100);err.append(float(abs(kd[:,0]-b).max()))
  row.append(t.stack([b,first,hit.sum(1),f.sum(1)],1).numpy())
 out.append(row)
out=np.array(out);base=np.load('p956b.npz');assert str(base['digest'])==digest and np.array_equal(out[:,k,:,:2],base['out'][:,:,:2]) and max(err)<2e-5
np.savez_compressed('p957.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p956b.npz'),out=out,digest=digest,elapsed=elapsed,err=err);print('done')
