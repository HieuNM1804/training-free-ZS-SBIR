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
start=time.time();b=np.load('p931b.npz');u=np.load('p966.npz');assert str(u['ref'])==str(cap['sha']) and np.array_equal(idx,b['idx'])
with open('read966.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(u['sha'])
Z=np.memmap('read966.bin',mode='c',dtype='<f4').reshape(N+len(y),-1);B=Z[:,3072:].reshape(len(Z),2,2053);rows=[];err=[]
v=np.load('p968.npz');R=[];delta=[]
for j,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();s=(post(q)@H.T)[[3,5]];w=t.from_numpy(B[N+j,:,:2048].copy()).view(8,512).cuda();s=t.cat([s,post(w)@H.T]).cpu();a=evaluate(s,int(y[j]));rows.append(a.numpy());z=((s[[0,3]]+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;h=(labs[z]==int(y[j])).double();hit=h.cumsum(1);v0=h*hit/t.arange(1,cut+1);count=h.sum(1);d=count.clamp_min(1).reciprocal();parts=t.stack([(v0*(hit==1)).sum(1),(v0*((hit>1)&(hit<=10))).sum(1),(v0*(hit>10)).sum(1)],1);R.append(t.cat([parts,count[:,None]],1).numpy());contrib=t.cat([(parts[1]-parts[0])*d.mean(),((d[1]-d[0])*parts.sum(1).mean()).view(1)]);delta.append(contrib.numpy())
rows=np.array(rows);assert np.array_equal(rows,v['rows']);err=np.max(abs(np.array(delta).sum(1)-(rows[:,0,3].astype(float)-rows[:,0,0])));assert err<1.e-6,err
np.savez_compressed('p970.npz',code=sha(__file__),ref=sha('p968.npz'),idx=idx,y=y,R=R,d=delta,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),err=err);print('done')
