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

B=t.cat([h@T for h in H.split(128)]);X=[];W=[];A=[]
for i,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();s=(post(q)@H.T).cpu();Z=s[3].log()-s[0].log();L=(90*((q[3]-q[0])@B.T)).cpu();X.append(t.stack([Z,L]));A.append(evaluate(s,int(y[i]))[0].numpy());ws=[]
 for raw in [s[5],(q[5]@F.T).cpu()]:
  g=((raw+1)*.5).clamp(t.finfo(t.float32).eps,1.);ix=g.topk(cut).indices;h=labs[ix]==int(y[i]);p=ix[h];b=ix[~h];w=t.zeros(N,dtype=t.double)
  if len(p):
   a=1./((t.where(h)[0].double()+1)*len(p));w[p]=a*t.searchsorted(-g[b],-g[p]);w[b]=-t.cat([a.flip(0).cumsum(0).flip(0),t.zeros(1)])[t.searchsorted(-g[p],-g[b],right=True)]
  assert abs(w.sum())<1e-8;ws.append(w)
 W.append(t.stack(ws))
X=t.stack(X).double();W=t.stack(W);Y=t.from_numpy(y);assert X.isfinite().all()
f=(Y[:,None]==Y).double();f.fill_diagonal_(0);o=(Y[:,None]!=Y).double();Z=t.stack([(W*r).sum(2)for r in [X[:,0:1],X[:,1:2]]]);out=[]
for u in X.unbind(1):out.append(t.stack([(W*r[:,None]).sum(2) for r in [u,(f/f.sum(1,True))@u,(o/o.sum(1,True))@u]]))
np.savez_compressed('p928.npz',code=sha(__file__),cache=str(cap['sha']),v=t.stack(out).numpy(),mass=W.clamp_min(0).sum(2).numpy(),ap=A,y=y,idx=idx);print('done')
