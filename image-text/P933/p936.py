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


ref=np.load('p935.npz');assert np.array_equal(ref['idx'],idx) and np.array_equal(ref['y'],y)
A=[];chk=[];top=[];a=[]
for j,name in enumerate(['dd','parity','random']):
 f='map'+name+'.bin';assert sha(f)==str(ref['maps'][j]);a.append(np.memmap(f,mode='c',dtype='<f4').reshape(len(y),32875))
for i,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();z=t.from_numpy(np.stack([v[i] for v in a])).cuda();s=t.cat([post(q)@H.T,(90*z).softmax(1)@H.T],0).cpu();d=evaluate(s,int(y[i]));A.append(d.numpy());ids=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices[:,:200];top.append((labs[ids]==int(y[i])).sum(1).numpy())
 if i in (0,len(y)-1):
  kd=metrics.evaluate_batch([(row,int(y[i]))for row in s],labs,200 if k else 0,200 if k else 100);chk.append(float(abs(d[0]-kd[:,0]).max()))
assert max(chk)<2e-5;np.savez_compressed('p936.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p935.npz'),cache=str(cap['sha']),A=A,hits=top,err=chk);print('done')
