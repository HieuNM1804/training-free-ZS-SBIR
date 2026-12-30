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
f,part,flip=map(index,(1,2,4));native=P[:,0].contiguous();print('index',N)
def score(x):
 assert x.shape==(3072,)
 q=t.from_numpy(x).reshape(6,512).cuda();u=post(q);a=u@f.T
 return t.stack([(q@native.T)[0],a[5],a[3],(u@part.T)[3],(u@flip.T)[3]]).cpu()
vals=[];checks=[];store=np.lib.format.open_memmap('scores903.npy',mode='w+',dtype='<f4',shape=(len(y),5,N))
for i,x in enumerate(Q):
 z=score(x);store[i]=z.numpy();target=int(y[i]);v=evaluate(z,target);vals.append(v.numpy())
 if i%100==0 or i==len(y)-1:
  kd=metrics.evaluate_batch([(row,target)for row in z],labs,200 if k else 0,200 if k else 100);checks.append(float(abs(kd[:,0]-v[0]).max()));print(i,checks[-1])
store.flush();assert max(checks)<2e-5
vals=np.stack(vals);expected=np.stack([ref['ap'][0,:,0],ref['ap'][8,:,5],ref['ap'][8,:,3]],1)
drift=abs(vals[:,0,:3]-expected);print('baseline',drift.max(0));assert drift.max()<2e-5
rank=[]
for i,s in enumerate(store):
 z=((t.from_numpy(s)+1)*.5).clamp(t.finfo(t.float32).eps,1.);ids=z.topk(cut).indices[:,:200];hit=labs[ids]==int(y[i]);assert (hit.float().mean(1).numpy()==vals[i,1]).all()
 first=t.where(hit,t.arange(200)+1,201).min(1).values
 base=ids[2];old=hit[2];wins=[]
 for j in [3,4]:
  inside=t.isin(base,ids[j]);entered=int(hit[j].sum()-(old&inside).sum());exited=int((old&~inside).sum());assert entered-exited==hit[j].sum()-old.sum()
  # Strict inversions in the original P376 top 200. Score ties excluded.
  margin=z[:,base[old],None]-z[:,None,base[~old]]
  wins.extend([entered,exited,int(((margin[2]<0)&(margin[j]>0)).sum()),int(((margin[2]>0)&(margin[j]<0)).sum()),margin[2].numel()])
 rank.append([*first.tolist(),*wins]);
np.savez_compressed('p903.npz',v=vals,rank=rank,checks=checks,drift=drift.max(0),y=y,idx=idx,code=sha(__file__),parent=sha('p902.npz'),ref=sha('p897.npz'),scores=sha('scores903.npy'));print('done')
