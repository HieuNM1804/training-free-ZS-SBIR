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
rows=[];ns=[]
for i,v in enumerate(Z):
 ok=labs.numpy()==y[i];pos=np.flatnonzero(ok);neg=np.flatnonzero(~ok);row=[];nn=[]
 for j in (3,6):
  x=np.log(v[j].astype(float));ix=neg[np.argsort(x[neg])];w=x[ix];l=np.searchsorted(w,x[pos])-1;r=np.searchsorted(w,x[pos],side='right');valid=(l>=0)&(r<len(w));lo=ix[l.clip(0)];hi=ix[r.clip(max=len(w)-1)];valid&=(x[pos]-x[lo]<=.05)&(x[hi]-x[pos]<=.05)
  top=np.isin(pos,np.argsort(-x)[:200]);wins=(np.sign(v[:,pos]-v[:,lo])+np.sign(v[:,pos]-v[:,hi]))*.25+.5
  assert (wins[j]==.5).all() or (wins[j,valid]==.5).all()
  for m in [valid,valid&top]:
   nn.append(m.sum());row.append(np.r_[wins[:,m].mean(1),np.mean(x[pos[m]]-.5*(x[hi[m]]+x[lo[m]]))] if m.any() else np.full(8,np.nan))
 rows.append(row);ns.append(nn)
np.savez_compressed('p916.npz',code=sha(__file__),src=sha('p914.npz'),W=rows,n=ns);print('done')
