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
start=time.time();a=np.load('p931b.npz');b=np.load('p961.npz');assert np.array_equal(idx,a['idx']) and np.array_equal(idx,b['idx'])
g=t.tensor(np.unique(b['groups'],return_inverse=True)[1],device='cuda',dtype=t.long);random=g[t.randperm(len(g),device='cuda')];single=t.arange(len(g),device='cuda');out=[];err=[]
for j,x in enumerate(Q):
 q=post(t.from_numpy(x).view(6,512).cuda())[[3,5]];ids=a['R'][j,:,:3].astype('int64');p=H[t.tensor(ids.clip(min=0),device='cuda')].double();q=q.double()[:,None,:];v=q*p;s=v.sum(-1);rows=[]
 for G in [g,single,random]:
  r=t.zeros_like(v).scatter_add_(-1,G.expand_as(v),v);u=r.argmax(-1);outside=(G!=u[...,None]);n=(v*outside).sum(-1);l=(q*outside).sum(-1);h=(p*outside).sum(-1);z=n/(l*h);rows.extend([z,n,n/l,n/h,n/s]);err.append((s-n-r.amax(-1)).abs().max().item())
 out.append(t.stack(rows+[s],-1).cpu().numpy())
assert np.isfinite(out).all() and max(err)<1e-10
np.savez_compressed('p963.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p961.npz'),vals=out,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
