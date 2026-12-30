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
for i,j in enumerate(src['sources']):
 assert j>=0 and labs[j]==int(y[i]);n=cut;order=((1+S[i])*.5).clamp(t.finfo(t.float32).eps,1).topk(n).indices;hit=(labs[order]==int(y[i])).float();other=t.stack([h[o!=int(j)][:cut-1] for h,o in zip(hit,order)])
 def ap(h):
  z=h[:,:cut];return (z*z.cumsum(1)/t.arange(1,cut+1)).sum(1)/z.sum(1).clamp_min(1)
 b=evaluate(S[i],int(y[i]))[0];first=ap(t.cat([t.ones((2,1)),other],1));assert t.equal(ap(hit),b) and t.all(first>=b-2e-6)
 out.append(t.stack([b,first,hit.sum(1),ap(hit),t.where(order==int(j),t.arange(n)+1,n+1).min(1).values,hit[:,-1]],1).numpy())
assert np.array_equal(np.array(out)[:,:,0],a['ap'][:,[3,5]])
np.savez_compressed('p956b.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p931b.npz'),src=sha('p946.npz'),out=out,digest=digest,elapsed=elapsed);print('done')
