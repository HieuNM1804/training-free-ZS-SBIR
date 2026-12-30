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
a=np.load('p914.npz');assert str(a['scores'])==sha('scores914.npy');Z=np.load('scores914.npy',mmap_mode='c');base=np.load('p903.npz');out=[];err=[];check=[]

ref=np.load('p915.npz');assert np.array_equal(ref['y'],y)
C=len(np.unique(y));L=labs.cuda();groups=[t.where(L==c)[0]for c in range(C)];assert sum(map(len,groups))==N
for j in (3,0,2):
 for n in dict.fromkeys([cut,N]):
  W=t.zeros((N,N),device='cuda',dtype=t.double);D=[]
  for i,x in enumerate(Z):
   c=int(y[i]);s=((t.from_numpy(x[j])+1)*.5).clamp(t.finfo(t.float32).eps,1.);ids=s.topk(n).indices;hit=labs[ids]==c;h=int(hit.sum());r=t.where(hit)[0]+1
   if not h:D.append((0,0,0,1));continue
   p=ids[hit];b=ids[~hit];w=1./(r.double()*h);ap=(w*t.arange(1,h+1)).sum().item();strict=(w*t.searchsorted(-s[b],-s[p])).sum().item();ties=1-ap-strict;assert ties>-1e-10
   D.append((ap,strict,max(0,ties),0));g=s.cuda();p=p.cuda();w=w.cuda()
   if n==N:W.index_add_(0,p,((g[p,None]<g[None,:])&(L!=c)[None,:])*w[:,None])
   elif len(b):
    b=b.cuda();W[p[:,None],b[None,:]]+=(g[p,None]<g[None,b])*w[:,None]
  D=np.array(D);M=t.zeros((4,C,C),dtype=t.double,device='cuda')
  for c,p in enumerate(groups):
   for d,b in enumerate(groups):
    u=W[p[:,None],b[None,:]];v=W[b[:,None],p[None,:]].T
    M[:,c,d]=t.stack((u.sum(),t.minimum(u,v).sum(),(u*(v>0)).sum(),((u>0)&(v>0)).sum()))
  M=M.cpu().numpy();del W
  assert abs(M[0].sum()-D[:,1].sum())<1e-7 and np.allclose(M[1],M[1].T)
  if n==cut:assert abs(D[:,0]-ref['D'][:,0,j]).max()<2e-5
  out.append((j,n));check.append(D);err.append(M);print(j,n,D.mean(0),M[1].sum()/2/len(y))
np.savez_compressed('p921.npz',code=sha(__file__),src=sha('p915.npz'),config=out,D=check,M=err,y=y,idx=idx);print('done')
