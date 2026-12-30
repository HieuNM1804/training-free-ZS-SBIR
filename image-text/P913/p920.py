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
 pos=np.flatnonzero(L==y[i]);neg=np.flatnonzero(L!=y[i]);row=[];nn=[]
 for j in (0,1):
  x=v[j].astype(float);ix=neg[np.argsort(x[neg])];w=x[ix];l=np.searchsorted(w,x[pos])-1;r=np.searchsorted(w,x[pos],'right');valid=(l>=0)&(r<len(w));a=ix[l.clip(0)];b=ix[r.clip(max=len(w)-1)];valid&=(x[pos]-x[a]<=.005)&(x[b]-x[pos]<=.005)
  top=np.isin(pos,np.argsort(-x)[:200]);m=np.vstack([x,hn,res,null,np.log(v[3].astype(float))]);u=m[:,pos]-m[:,a];t0=m[:,pos]-m[:,b];t1=np.clip(-t0[0]/(u[0]-t0[0]).clip(1e-12),0,1);vals=np.vstack([t1*u+(1-t1)*t0,.5+.5*(t1*np.sign(u)+(1-t1)*np.sign(t0))]);
  for mask in [valid,valid&top]:
   nn.append(mask.sum());row.append(vals[:,mask].mean(1) if mask.any() else np.full(10,np.nan))
 out.append(row);ns.append(nn)
assert np.nanmax(abs(np.array(out)[:,:,0]))<1e-10
np.savez_compressed('p920.npz',code=sha(__file__),src=sha('p918.npz'),W=out,n=ns);print('done')
