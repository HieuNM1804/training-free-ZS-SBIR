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
Z=np.memmap('read966.bin',mode='c',dtype='<f4').reshape(N+len(y),-1);B=Z[:,3072:].reshape(len(Z),2,2053);rows=[];err=[];control=[];perm=t.randperm(512,generator=t.Generator().manual_seed(42)).cuda()
for j,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();s=(post(q)@H.T)[[3,5]];w=t.from_numpy(B[N+j,:,:2048].copy()).view(2,4,512).cuda().double();orig=t.nn.functional.normalize(q[[3,5]].double(),dim=-1)[:,None];cos=(orig*t.nn.functional.normalize(w,dim=-1)).sum(-1,True);c0=cos.amax(1,True);u=w-(w*orig).sum(-1,True)*orig;r=u[:,3:,perm];r=r-(r*orig).sum(-1,True)*orig
 d=t.nn.functional.normalize(t.cat([u,r,r],1),dim=-1);cc=t.cat([c0.expand(-1,5,-1),cos[:,3:]],1);z=(cc*orig+(1-cc.square()).clamp_min(0).sqrt()*d).float();control.append(float(((z.double()*orig).sum(-1,True)-cc).abs().max()));s=t.cat([s,post(z.reshape(-1,512))@H.T]).cpu();a=evaluate(s,int(y[j]));rows.append(a.numpy());
 if j%200==0 or j==len(Q)-1:
  kd=metrics.evaluate_batch([(f,int(y[j]))for f in s],labs,200 if k else 0,200 if k else 100);err.append(float(abs(kd[:,0]-a[0]).max()))
rows=np.array(rows);assert max(err)<2e-5 and np.array_equal(rows[:,0,:2],b['ap'][:,[3,5]])
np.savez_compressed('p969.npz',code=sha(__file__),ref=sha('p966.npz'),b=sha('p931b.npz'),idx=idx,y=y,rows=rows,control=control,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),err=err);print('done')
