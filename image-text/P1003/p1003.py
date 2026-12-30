import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])



from scipy.spatial import cKDTree
A=t.from_numpy(V[:N,:512].copy()).cuda();G=t.empty_like(H)
for i in range(0,N,32):G[i:i+32]=post(A[i:i+32])
def one(x):
 q=t.from_numpy(x).view(6,512).cuda();p=post(q);s=p@H.T;o=p@G.T
 return t.stack([q[3]@F.T,s[3],q[0]@A.T,o[0],s[0],o[3],s[5]]).cpu()
S=t.stack([one(x)for x in Q]);assert S.isfinite().all();print('frozen')
a=np.load('p1001.npz');d=np.load('p968.npz');y=a['y'];lab=np.load('labels.npz')['p'];assert np.array_equal(idx,d['idx'])and np.array_equal(idx,a['idx']);out=[];errs=[]
for j,x in enumerate(S):
 z=((1+x)*.5).clamp(t.finfo(t.float32).eps,1);order=z.topk(cut).indices.numpy();h=lab[order]==y[j];ap=(h*h.cumsum(1)/np.arange(1,cut+1)).sum(1)/h.sum(1).clip(min=1);errs.append(abs(ap-np.r_[a['rows'][j,:6],d['rows'][j,0,1]]).max());r=np.flatnonzero(h[1])+1;p=order[1,r-1];g=z.cuda();N0=g[:,lab!=y[j]];counts=[]
 for i in range(0,len(p),128):
  gt=N0[:,None,:]>g[:,p[i:i+128],None];b=gt[1];c=b&gt[0];k0=c&gt[6];all7=gt.all(0);counts.append(t.stack([b,c,k0,all7]).sum(2))
 A=t.cat(counts,1).cpu().numpy() if counts else np.zeros((4,0));w=1./(r*max(1,len(p)));v=A@w;tie=1-ap[1]-v[0]-int(len(p)==0);assert tie>=-1e-8 and np.all(np.diff(v)<1e-8);out.append(np.r_[ap,len(p),v,tie,A.sum(1)])
 if j%300==0:print(j,time.time()-start)
assert max(errs)<1e-5,max(errs)
np.savez_compressed('p1003.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p1001.npz'),dd=sha('p968.npz'),stats=out,err=errs,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
