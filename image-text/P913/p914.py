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
def score(x):
 assert x.shape==(3072,)
 q=t.from_numpy(x).view(6,512).cuda();l=q@T.T;u=center(l);b=(90*l).softmax(1);c=unit(b);m=b@H.T
 return t.stack([(q@F.T)[3],(u@G.T)[3],m[3]/hn/b[3].norm(),m[3],(u@H.T)[3]/hn,(c@G.T)[3],m[5]]).cpu()
store=np.lib.format.open_memmap('scores914.npy',mode='w+',dtype='<f4',shape=(len(y),7,N))
for i,x in enumerate(Q):
 store[i]=score(x).numpy()
 if i%200==0:print(i)
store.flush();assert np.isfinite(store).all()
base=np.load('p903.npz');assert sha('scores903.npy')==str(base['scores']);old=np.load('scores903.npy',mmap_mode='r');diff=np.max(abs(store[:,[3,6]]-old[:,[2,1]]));assert diff==0,diff
np.savez_compressed('p914.npz',src=sha('p903.npz'),code=sha(__file__),scores=sha('scores914.npy'),drift=diff);print('done')
