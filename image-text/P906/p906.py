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
def index(b):
 G=t.empty((N,len(T)),device='cuda')
 for j in range(0,N,32):
  x=P[j:j+32];v=post(x[:,b].contiguous())
  if b!=1:v=(v+post(x[:,b+1].contiguous()))*.5
  G[j:j+32]=v
 assert (G.sum(1)-1).abs().max()<1e-5
 return G
f=index(1);p=index(2);h=t.empty_like(f);g=t.empty_like(p)
for j in range(0,N,32):
 a,b=f[j:j+32],p[j:j+32];u,i=t.sort(a,descending=True,stable=True);v,l=t.sort(b,descending=True,stable=True)
 h[j:j+32].scatter_(1,i,v);g[j:j+32].scatter_(1,l,u)
assert (h.sum(1)-1).abs().max()<1e-5 and (g.sum(1)-1).abs().max()<1e-5
print('index',N);S=np.lib.format.open_memmap('scores906.npy',mode='w+',dtype='<f4',shape=(len(y),4,N))
for i,q in enumerate(Q):
 u=post(t.from_numpy(q).reshape(6,512).cuda());S[i]=t.stack([(u@x.T)[3] for x in (f,h,g,p)]).cpu().numpy()
 if i%250==0:print(i)
S.flush();assert sha('scores903.npy')==str(np.load('p903.npz')['scores']);prev=np.load('scores903.npy',mmap_mode='r');drift=np.max(abs(S[:,[0,3]]-prev[:,2:4]));print('drift',drift);assert drift==0
np.savez_compressed('p906.npz',sha=sha('scores906.npy'),src=sha('p903.npz'),code=sha(__file__),drift=drift);print('done')
