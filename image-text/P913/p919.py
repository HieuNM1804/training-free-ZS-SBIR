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
rows=[];ns=[];hn=np.load('p899.npz')['h'][:,2].astype(float);errors=[]
L=labs.numpy();mu=(np.bincount(L,weights=hn)/np.bincount(L))[L];res=hn-mu;null=res.copy();rng=np.random.default_rng(42)
for c in np.unique(L):null[L==c]=rng.permutation(res[L==c])
fields=np.stack([hn,mu,res,null]);ref=np.load('p917.npz')
out=[]
for i,v in enumerate(Z):
 pos=np.flatnonzero(L==y[i]);neg=np.flatnonzero(L!=y[i]);mask=np.ones(len(pos),bool);stats=[]
 for j,x in enumerate([np.log(v[2].astype(float)),np.log(v[3].astype(float))-mu-null]):
  ix=neg[np.argsort(x[neg])];w=x[ix];l=np.searchsorted(w,x[pos])-1;r=np.searchsorted(w,x[pos],'right');mask&=(l>=0)&(r<len(w));a=ix[l.clip(0)];b=ix[r.clip(max=len(w)-1)];mask&=(x[pos]-x[a]<=.05)&(x[b]-x[pos]<=.05)
  for h in ([res,null] if j==0 else [null]):
   u=h[pos]-h[a];t0=h[pos]-h[b];stats.extend([.5*(u+t0),.5+.25*(np.sign(u)+np.sign(t0))])
 top=np.isin(pos,np.argsort(-v[6])[:200]);out.append([np.array(stats)[:,m].mean(1) if m.any() else np.full(6,np.nan) for m in [mask,mask&top]]);ns.append([mask.sum(),(mask&top).sum()])
np.savez_compressed('p919.npz',code=sha(__file__),src=sha('p918.npz'),W=out,n=ns);print('done')
