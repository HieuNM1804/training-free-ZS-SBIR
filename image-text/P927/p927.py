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
C=len(np.unique(y));out=[];err=[];sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
J=[];B=t.cat([h@T for h in H.split(128)]);A=[];Z=[]
for n in dict.fromkeys([cut,N]):
 r=t.arange(1,n+1).double();Y=t.from_numpy(y).long();U=t.zeros((C,5,N),dtype=t.double);E=t.zeros_like(U);V0=t.zeros(C,N,dtype=t.double);D=[]
 for i,x in enumerate(Q):
  q=t.from_numpy(x).view(6,512).cuda();b=post(q);c=int(y[i]);s=(b@H.T).cpu()[[0,1,2,3,5]]
  if n==cut:
   A.append((90*((q[0]-q[3])@B.T)).cpu());Z.append(s[0].log()-s[3].log())
  ix=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;hit=(labs[ix]==c).double();h=hit.sum(1,keepdim=True);ap=(hit*hit.cumsum(1)/r).sum(1)/h[:,0].clamp_min(1)
  loss=(1-hit)*(hit/r).flip(1).cumsum(1).flip(1)/h.clamp_min(1);empty=(h[:,0]==0).double();assert abs(ap+loss.sum(1)+empty-1).max()<1e-9
  E[c].scatter_add_(1,ix,hit*hit.cumsum(1)/r/h.clamp_min(1))
  U[c].scatter_add_(1,ix,loss);D.append(t.stack([ap,empty]).numpy())
  if n==cut and i in (0,len(y)-1):
   kd=metrics.evaluate_batch([(row,c) for row in s],labs,200 if k else 0,200 if k else 100);err.append(max(abs(ap.numpy()-kd[:,0].cpu().numpy())))
 out.append((n,U,D,E,V0))


assert max(err)<2e-5,max(err)

A=t.stack(A).double();Z=t.stack(Z).double();assert Z.isfinite().all() and A.isfinite().all()
gen=t.Generator().manual_seed(42);perm=t.arange(N)
for c in range(C):
 j=t.where(labs==c)[0];perm[j]=j[t.randperm(len(j),generator=gen)]
for n,U,D,E,_ in out:
 tab=[]
 for mat in (U,E):
  W=mat[:,0]-mat[:,3];r=W.clone();p=mat[:,:4].mean(1)
  for c in range(C):
   mask=labs==c;w=p[:,mask];r[:,mask]-=w*(W[:,mask].sum(1)/w.sum(1).clamp_min(1e-30))[:,None];assert abs(r[:,mask].sum(1)).max()<1e-9
  R=t.zeros(C,4,dtype=t.double)
  for b in (0,1):
   d=t.arange(C)%2==b;f=((Y%2!=b)[:,None]&(Y[:,None]!=labs)).double();f/=f.sum(0);a=(A*f).sum(0);z=(Z*f).sum(0);R[d]=r[d]@t.stack([z,a,z-a,z[perm]]).T
  tab.append(R.numpy())
 J.append(tab)
np.savez_compressed('p927.npz',code=sha(__file__),cache=str(cap['sha']),n=[o[0]for o in out],ap=out[0][2],R=J,y=y,idx=idx,err=err);print('done')
