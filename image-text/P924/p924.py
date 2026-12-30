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
cap=np.load('p902.npz');ref=np.load('p897.npz');assert sha('features871.bin')==str(cap['old'])==str(ref['cache']) and sha('f902.bin')==str(cap['sha']);assert np.array_equal(ref['y'],y)
Q=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[N:,:3072]
P=t.from_numpy(np.memmap('f902.bin',mode='c',dtype='<f4').reshape(N,-1)[:,:3072].copy()).cuda().view(N,6,512)
unit=lambda z:t.nn.functional.normalize(z,dim=1)
center=lambda z:unit(z-z.mean(1,keepdim=True))
F=P[:,1].contiguous();G,H=[t.empty(N,len(T),device='cuda') for _ in range(2)]
for i in range(0,N,32):
 l=F[i:i+32]@T.T;G[i:i+32]=center(l);H[i:i+32]=(90*l).softmax(1)
hn=H.norm(dim=1);print('index',N)

ref=np.load('p897.npz');C=len(np.unique(y));out=[];err=[];sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
J=[]
for n in dict.fromkeys([cut,N]):
 r=t.arange(1,n+1).double();Y=t.from_numpy(y).long();U=t.zeros((C,5,N),dtype=t.double);E=t.zeros_like(U);V0=t.zeros(C,N,dtype=t.double);D=[]
 for i,x in enumerate(Q):
  q=t.from_numpy(x).view(6,512).cuda();b=post(q);c=int(y[i]);s=(b@H.T).cpu()[[0,1,2,3,5]]
  ix=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;hit=(labs[ix]==c).double();h=hit.sum(1,keepdim=True);ap=(hit*hit.cumsum(1)/r).sum(1)/h[:,0].clamp_min(1)
  loss=(1-hit)*(hit/r).flip(1).cumsum(1).flip(1)/h.clamp_min(1);empty=(h[:,0]==0).double();assert abs(ap+loss.sum(1)+empty-1).max()<1e-9
  E[c].scatter_add_(1,ix,hit*hit.cumsum(1)/r/h.clamp_min(1))
  U[c].scatter_add_(1,ix,loss);D.append(t.stack([ap,empty]).numpy())
  if n==cut:err.append(max(abs(ap.numpy()-ref['ap'][8,i,[0,1,2,3,5]])))
 out.append((n,U,D,E,V0))


assert max(err)<2e-5,max(err)
rows=[];gen=t.Generator().manual_seed(42)
for n,U,D,E,_ in out:
 X=U[:,:4];R=t.zeros_like(X);perm=t.arange(N)
 for h in range(C):
  ix=t.where(labs==h)[0];z=X[:,:,ix];a=z.sum(-1,keepdim=True);p=z.sum(1,keepdim=True)/a.sum(1,keepdim=True).clamp_min(1e-300)
  R[:,:,ix]=z-a*p;perm[ix]=ix[t.randperm(len(ix),generator=gen)]
 assert R.sum(2).abs().max()<1e-9
 v=t.zeros(2,3,C,4,dtype=t.double)
 for parity in (0,1):
  op=t.arange(C)%2!=parity;res=(R[op,0]-R[op,3]).sum(0);g=t.zeros_like(res)
  for c in range(C):
   mask=labs==c;w=res[mask];m=w.median();u=(w>m).double();u[w==m]=(len(w)*.5-u.sum())/(w==m).sum();g[mask]=2*u-1
  for r,b in enumerate((g,g[perm])):
   for d,M in enumerate((R,X,E[:,:4])):v[r,d,~op]=M[~op]@b
 rows.append(v.numpy());print(n,v[0,0].mean(0))
np.savez_compressed('p924.npz',code=sha(__file__),ref=sha('p897.npz'),err=err,n=[o[0]for o in out],D=[o[2]for o in out],R=rows,y=y,idx=idx);print('done')
